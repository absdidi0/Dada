"""
model_registry/registry.py — نظام تسجيل النماذج
=================================================
يحفظ كل نموذج مع:
  - إصداره وتاريخ التدريب
  - metrics التدريب (Sharpe, IC, WF_consistency)
  - مسار الملف
  - هل هو promoted للإنتاج أم لا

يمنع ترقية نموذج لم يجتز Walk-Forward.
"""

import json
import os
import time
import shutil
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
from utils.logger import get_logger

logger = get_logger(__name__)

REGISTRY_DIR  = 'data/model_registry'
REGISTRY_FILE = f'{REGISTRY_DIR}/registry.json'


@dataclass
class ModelRecord:
    model_id:      str
    model_type:    str          # 'ensemble' | 'alpha_miner' | 'ppo' | 'signal'
    version:       int
    trained_at:    str
    artifact_path: str          # مسار الملف المحفوظ

    # Training metrics
    train_sharpe:   float = 0.0
    oos_sharpe:     float = 0.0
    wf_consistency: float = 0.0   # نسبة نوافذ WF إيجابية
    ic_oos:         float = 0.0   # للـ alpha models
    n_trades:       int   = 0

    # Status
    promoted:       bool  = False  # True = في الإنتاج الآن
    wf_passed:      bool  = False  # اجتاز Walk-Forward؟
    notes:          str   = ''

    # Gate thresholds used
    min_wf_consistency: float = 0.55
    min_oos_sharpe:     float = 0.20

    @property
    def passed_gate(self) -> bool:
        """هل النموذج اجتاز كل شروط الترقية؟"""
        return self.wf_passed and self.wf_consistency >= self.min_wf_consistency

    def to_dict(self) -> Dict:
        return asdict(self)


class ModelRegistry:
    """
    نظام مركزي لتسجيل وإدارة النماذج.

    Usage:
        registry = ModelRegistry()
        record = registry.register(
            model_type='ensemble',
            artifact_path='data/ensemble.pkl',
            metrics={'train_sharpe': 1.2, 'oos_sharpe': 0.8, 'wf_consistency': 0.7},
        )
        if registry.can_promote(record.model_id):
            registry.promote(record.model_id)
    """

    def __init__(self, registry_dir: str = REGISTRY_DIR):
        self.registry_dir = registry_dir
        os.makedirs(registry_dir, exist_ok=True)
        self.registry_file = f'{registry_dir}/registry.json'
        self._records: Dict[str, ModelRecord] = {}
        self._load()

    # ── Registration ─────────────────────────────
    def register(self,
                 model_type:   str,
                 artifact_path: str,
                 metrics:      Dict,
                 notes:        str = '') -> ModelRecord:
        """سجّل نموذجاً جديداً — يُعيد ModelRecord"""

        # احسب الإصدار
        existing = [r for r in self._records.values() if r.model_type == model_type]
        version  = max((r.version for r in existing), default=0) + 1

        model_id = f"{model_type}_v{version}_{int(time.time())}"

        # انسخ الـ artifact إلى مجلد الـ registry
        dest_dir  = f"{self.registry_dir}/{model_type}"
        os.makedirs(dest_dir, exist_ok=True)
        dest_path = f"{dest_dir}/{model_id}{os.path.splitext(artifact_path)[-1]}"
        try:
            if os.path.exists(artifact_path):
                shutil.copy2(artifact_path, dest_path)
            else:
                dest_path = artifact_path   # لا يوجد ملف بعد
        except Exception as e:
            logger.warning(f"Registry: could not copy artifact: {e}")
            dest_path = artifact_path

        # اقرر هل اجتاز WF
        wf_cons  = metrics.get('wf_consistency', 0.0)
        min_wf   = metrics.get('min_wf_consistency', 0.55)
        min_oos  = metrics.get('min_oos_sharpe', 0.20)
        oos_sh   = metrics.get('oos_sharpe', metrics.get('ic_oos', 0.0))
        wf_passed = (wf_cons >= min_wf) and (abs(oos_sh) >= min_oos)

        record = ModelRecord(
            model_id       = model_id,
            model_type     = model_type,
            version        = version,
            trained_at     = time.strftime('%Y-%m-%d %H:%M:%S'),
            artifact_path  = dest_path,
            train_sharpe   = metrics.get('train_sharpe', 0.0),
            oos_sharpe     = oos_sh,
            wf_consistency = wf_cons,
            ic_oos         = metrics.get('ic_oos', 0.0),
            n_trades       = metrics.get('n_trades', 0),
            wf_passed      = wf_passed,
            min_wf_consistency = min_wf,
            min_oos_sharpe     = min_oos,
            notes          = notes,
        )
        self._records[model_id] = record
        self._save()

        status = '✅ PASSED GATE' if record.passed_gate else '⚠️ FAILED GATE'
        logger.info(
            f"Registry: registered {model_id} | {status} | "
            f"WF={wf_cons:.2f} | OOS_Sh={oos_sh:.3f}"
        )
        return record

    # ── Promotion ────────────────────────────────
    def can_promote(self, model_id: str) -> bool:
        rec = self._records.get(model_id)
        if not rec:
            return False
        return rec.passed_gate

    def promote(self, model_id: str) -> bool:
        """ترقية نموذج للإنتاج — يُلغي ترقية الإصدار السابق"""
        if not self.can_promote(model_id):
            logger.warning(f"Registry: cannot promote {model_id} — gate not passed")
            return False

        rec = self._records[model_id]
        # أُلغِ ترقية كل النماذج من نفس النوع
        for r in self._records.values():
            if r.model_type == rec.model_type and r.promoted:
                r.promoted = False
        rec.promoted = True
        self._save()
        logger.info(f"Registry: ✅ PROMOTED {model_id} to production")
        return True

    def get_production_model(self, model_type: str) -> Optional[ModelRecord]:
        """أعِد النموذج المرقّى حالياً لنوع معين"""
        candidates = [r for r in self._records.values()
                      if r.model_type == model_type and r.promoted]
        if not candidates:
            return None
        return max(candidates, key=lambda r: r.version)

    def get_latest(self, model_type: str) -> Optional[ModelRecord]:
        """أحدث نموذج مسجّل (بغض النظر عن الترقية)"""
        candidates = [r for r in self._records.values()
                      if r.model_type == model_type]
        if not candidates:
            return None
        return max(candidates, key=lambda r: r.version)

    def get_history(self, model_type: str) -> List[ModelRecord]:
        return sorted(
            [r for r in self._records.values() if r.model_type == model_type],
            key=lambda r: r.version
        )

    # ── Summary ──────────────────────────────────
    def summary(self) -> str:
        lines = ['Model Registry Summary', '=' * 40]
        for mt in sorted({r.model_type for r in self._records.values()}):
            prod = self.get_production_model(mt)
            hist = self.get_history(mt)
            lines.append(
                f"  {mt}: {len(hist)} versions | "
                f"production={'v'+str(prod.version) if prod else 'none'} | "
                f"WF={prod.wf_consistency:.2f if prod else 0:.2f}"
                if prod else
                f"  {mt}: {len(hist)} versions | production=none"
            )
        return '\n'.join(lines)

    # ── Persistence ──────────────────────────────
    def _save(self):
        try:
            data = {k: v.to_dict() for k, v in self._records.items()}
            with open(self.registry_file, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Registry save error: {e}")

    def _load(self):
        try:
            if not os.path.exists(self.registry_file):
                return
            with open(self.registry_file) as f:
                data = json.load(f)
            for k, v in data.items():
                self._records[k] = ModelRecord(**v)
            logger.info(f"Registry loaded: {len(self._records)} records")
        except Exception as e:
            logger.warning(f"Registry load error: {e}")


model_registry = ModelRegistry()
