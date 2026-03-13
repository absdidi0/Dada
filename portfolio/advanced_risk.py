import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import json
import os
from utils.logger import get_logger

logger = get_logger(__name__)


class ContinuousLearning:
    def __init__(self, model_path: str = "models/"):
        self.model_path = model_path
        self.performance_history = []
        self.retrain_threshold = 100
        self.min_samples = 500
        self.last_retrain = datetime.now()
        
    def record_trade(self, trade: Dict):
        self.performance_history.append({
            'timestamp': datetime.now(),
            'signal': trade.get('signal'),
            'actual_result': trade.get('pnl', 0),
            'regime': trade.get('regime'),
            'strategy': trade.get('strategy')
        })
        
        if len(self.performance_history) >= self.retrain_threshold:
            self.should_retrain()
    
    def should_retrain(self) -> bool:
        if len(self.performance_history) < self.min_samples:
            return False
        
        recent = self.performance_history[-self.retrain_threshold:]
        
        wins = sum(1 for t in recent if t['actual_result'] > 0)
        win_rate = wins / len(recent)
        
        if win_rate < 0.4:
            logger.warning(f"Low win rate detected: {win_rate:.2%} - Consider retraining")
            return True
        
        return False
    
    def get_performance_stats(self) -> Dict:
        if not self.performance_history:
            return {}
        
        df = pd.DataFrame(self.performance_history)
        
        return {
            'total_trades': len(df),
            'win_rate': (df['actual_result'] > 0).mean(),
            'avg_pnl': df['actual_result'].mean(),
            'recent_win_rate': df.tail(50)['actual_result'].mean() if len(df) >= 50 else df['actual_result'].mean()
        }
    
    def adapt_parameters(self, current_params: Dict) -> Dict:
        stats = self.get_performance_stats()
        
        if stats.get('recent_win_rate', 0) < 0:
            current_params['risk_per_trade'] *= 0.8
            logger.info("Reducing risk due to recent losses")
        
        regime_performance = self.get_regime_performance()
        
        if regime_performance:
            best_regime = max(regime_performance.items(), key=lambda x: x[1])[0]
            worst_regime = min(regime_performance.items(), key=lambda x: x[1])[0]
            
            current_params['prefer_regime'] = best_regime
            current_params['avoid_regime'] = worst_regime
        
        return current_params
    
    def get_regime_performance(self) -> Dict:
        if not self.performance_history:
            return {}
        
        df = pd.DataFrame(self.performance_history)
        
        if 'regime' not in df.columns or df['regime'].isna().all():
            return {}
        
        return df.groupby('regime')['actual_result'].mean().to_dict()
    
    def save(self, filepath: str = "learning_history.json"):
        data = {
            'performance_history': [
                {
                    'timestamp': t['timestamp'].isoformat(),
                    'signal': t.get('signal'),
                    'actual_result': t.get('actual_result'),
                    'regime': t.get('regime'),
                    'strategy': t.get('strategy')
                }
                for t in self.performance_history
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Learning history saved: {len(self.performance_history)} trades")
    
    def load(self, filepath: str = "learning_history.json"):
        if not os.path.exists(filepath):
            return
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.performance_history = [
            {
                'timestamp': datetime.fromisoformat(t['timestamp']),
                'signal': t.get('signal'),
                'actual_result': t.get('actual_result'),
                'regime': t.get('regime'),
                'strategy': t.get('strategy')
            }
            for t in data.get('performance_history', [])
        ]
        
        logger.info(f"Loaded {len(self.performance_history)} trade records")


class AdaptiveRiskManager:
    def __init__(self, base_risk: float = 0.02, max_risk: float = 0.05):
        self.base_risk = base_risk
        self.max_risk = max_risk
        self.current_risk = base_risk
        
        self.max_daily_loss = 0.10
        self.max_drawdown = 0.20
        
        self.daily_pnl = 0
        self.peak_equity = 0
        self.current_equity = 0
        
        self.consecutive_losses = 0
        self.max_consecutive_losses = 5
        
        self.trading_hours = {
            'start': 0,
            'end': 23
        }
    
    def calculate_dynamic_risk(self, volatility: float, regime: str, confidence: float) -> float:
        base = self.base_risk
        
        vol_scalar = 1.0
        
        if volatility > 0.015:
            vol_scalar = 0.5
        elif volatility > 0.010:
            vol_scalar = 0.75
        elif volatility < 0.005:
            vol_scalar = 1.25
        
        regime_scalar = 1.0
        if regime == 'trending_up' or regime == 'trending_down':
            regime_scalar = 1.2
        elif regime == 'volatile':
            regime_scalar = 0.5
        elif regime == 'ranging':
            regime_scalar = 0.8
        
        confidence_scalar = confidence
        
        dynamic_risk = base * vol_scalar * regime_scalar * confidence_scalar
        
        dynamic_risk = max(dynamic_risk * 0.5, min(dynamic_risk, self.max_risk))
        
        self.current_risk = dynamic_risk
        
        return dynamic_risk
    
    def check_drawdown_protection(self, equity: float) -> bool:
        self.current_equity = equity
        
        if equity > self.peak_equity:
            self.peak_equity = equity
        
        drawdown = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 0
        
        if drawdown >= self.max_drawdown:
            logger.critical(f"MAX DRAWDOWN REACHED: {drawdown:.2%} - STOPPING TRADING")
            return False
        
        if drawdown > 0.10:
            self.current_risk = self.base_risk * 0.5
            logger.warning(f"High drawdown: {drawdown:.2%} - Reducing risk by 50%")
        
        return True
    
    def record_pnl(self, pnl: float):
        """سجّل الـ PnL مرة واحدة فقط بعد إغلاق كل صفقة"""
        self.daily_pnl += pnl

    def check_daily_loss(self, pnl: float = 0) -> bool:
        """فحص الحد اليومي — لا تُراكم pnl هنا؛ استخدم record_pnl()"""
        daily_loss_pct = abs(self.daily_pnl) / self.current_equity if self.current_equity > 0 else 0
        if daily_loss_pct >= self.max_daily_loss:
            logger.critical(f"DAILY LOSS LIMIT REACHED: {daily_loss_pct:.2%}")
            return False
        return True
    
    def check_consecutive_losses(self, result: float) -> bool:
        if result < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        
        if self.consecutive_losses >= self.max_consecutive_losses:
            logger.warning(f"Consecutive losses: {self.consecutive_losses} - Stopping")
            return False
        
        return True
    
    def check_trading_hours(self) -> bool:
        current_hour = datetime.now().hour
        
        if current_hour < self.trading_hours['start'] or current_hour > self.trading_hours['end']:
            return False
        
        return True
    
    def can_trade(self, equity: float, pnl: float = 0, result: float = None) -> Dict:
        checks = {
            'trading_hours': self.check_trading_hours(),
            'daily_loss': self.check_daily_loss(),
            'drawdown': self.check_drawdown_protection(equity),
        }
        
        if result is not None:
            checks['consecutive_losses'] = self.check_consecutive_losses(result)
        
        can_trade = all(checks.values())
        
        return {
            'can_trade': can_trade,
            'current_risk': self.current_risk,
            'checks': checks,
            'daily_pnl': self.daily_pnl,
            'consecutive_losses': self.consecutive_losses
        }
    
    def reset_daily(self):
        self.daily_pnl = 0
        self.consecutive_losses = 0


continuous_learning = ContinuousLearning()
adaptive_risk_manager = AdaptiveRiskManager()
