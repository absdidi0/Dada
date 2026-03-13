"""
Dashboard — مُصلَح للإنتاج
✅ Auto-refresh كل 30 ثانية
✅ Circuit Breaker status
✅ Online Learning stats
✅ Equity Curve من قاعدة البيانات
✅ Best/Worst trades
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional


class TradingDashboard:
    def __init__(self):
        self.title = '🥇 Gold AI Trading Bot'

    def render_header(self):
        st.set_page_config(page_title=self.title, layout='wide')
        st.title(self.title)
        st.caption(f"Last update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    def render_account_info(self, account_info: Dict):
        st.subheader('💰 Account')
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Balance',     f"${account_info.get('balance',     0):,.2f}")
        c2.metric('Equity',      f"${account_info.get('equity',      0):,.2f}")
        c3.metric('Margin',      f"${account_info.get('margin',      0):,.2f}")
        c4.metric('Free Margin', f"${account_info.get('free_margin', 0):,.2f}")

    def render_risk_metrics(self, risk: Dict):
        st.subheader('📊 Risk Metrics')
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Capital',   f"${risk.get('capital',     0):,.2f}")
        c2.metric('Daily PnL', f"${risk.get('daily_pnl',  0):+.2f}")
        c3.metric('Drawdown',  f"{risk.get('drawdown_pct', 0):.1f}%")
        c4.metric('Trades Today', risk.get('daily_trades', 0))

    def render_circuit_breaker(self, active: bool, errors: int):
        st.subheader('🔌 Circuit Breaker')
        if active:
            st.error(f'🚨 CIRCUIT BREAKER ACTIVE — {errors} consecutive errors')
        else:
            st.success(f'✅ Normal — Consecutive errors: {errors}')

    def render_positions(self, positions: Dict):
        st.subheader('📋 Open Positions')
        if not positions:
            st.info('No open positions')
            return
        rows = []
        for sym, pos in positions.items():
            rows.append({
                'Symbol': sym,
                'Side':   pos.get('side', '').upper(),
                'Entry':  f"${pos.get('entry_price', 0):.2f}",
                'SL':     f"${pos.get('stop_loss',   0):.2f}" if pos.get('stop_loss')   else '—',
                'TP':     f"${pos.get('take_profit', 0):.2f}" if pos.get('take_profit') else '—',
                'Lots':   pos.get('size', 0),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    def render_online_learning(self, ol_stats: Dict):
        if not ol_stats:
            return
        st.subheader('🧠 Online Learning')
        cols = st.columns(len(ol_stats))
        for i, (name, s) in enumerate(ol_stats.items()):
            with cols[i]:
                acc = s.get('recent_accuracy', 0)
                st.metric(name, f"{acc:.1%}")
                st.caption(f"Updates: {s.get('n_updates', 0)} | Weight: {s.get('weight', 1):.2f}")

    def render_equity_curve(self, equity_df: pd.DataFrame):
        if equity_df is None or equity_df.empty:
            return
        st.subheader('📈 Equity Curve')
        try:
            equity_df = equity_df.sort_values('timestamp')
            st.line_chart(equity_df.set_index('timestamp')['equity'])
        except Exception:
            pass

    def render_recent_trades(self, trades_df: pd.DataFrame):
        if trades_df is None or trades_df.empty:
            return
        st.subheader('🗂️ Recent Trades')
        show_cols = [c for c in ['timestamp', 'symbol', 'side', 'entry_price',
                                  'exit_price', 'pnl', 'strategy'] if c in trades_df.columns]
        st.dataframe(
            trades_df[show_cols].head(50).style.applymap(
                lambda v: 'color: green' if isinstance(v, (int, float)) and v > 0 else
                          ('color: red' if isinstance(v, (int, float)) and v < 0 else ''),
                subset=[c for c in ['pnl'] if c in show_cols]
            ),
            use_container_width=True
        )

    def render_system_health(self, mt5_connected: bool, last_update: datetime = None):
        st.subheader('🖥️ System Health')
        c1, c2 = st.columns(2)
        c1.metric('MT5',         '🟢 Connected' if mt5_connected else '🔴 Disconnected')
        c2.metric('Last Update', last_update.strftime('%H:%M:%S')
                                 if last_update else '—')

    # ─────────────────────────────────────────────
    #  Live Dashboard مع Auto-Refresh
    # ─────────────────────────────────────────────

    @staticmethod
    def run_live_dashboard():
        import time as _time
        import streamlit as st

        db = TradingDashboard()
        db.render_header()

        # جلب البيانات
        try:
            from execution.executor import executor
            status = executor.get_status()
            risk   = executor.get_risk_summary()
        except Exception:
            status, risk = {}, {}

        db.render_account_info(status.get('account', {}))

        col_left, col_right = st.columns([2, 1])
        with col_left:
            # Equity Curve من DB
            try:
                from utils.database import db as _db
                eq_df = _db.get_equity_df(limit=1000)
                db.render_equity_curve(eq_df)
            except Exception:
                pass

            # Recent Trades
            try:
                from utils.database import db as _db
                td = _db.get_trades_df(limit=50)
                db.render_recent_trades(td)
            except Exception:
                pass

        with col_right:
            db.render_risk_metrics(risk)
            db.render_circuit_breaker(
                risk.get('circuit_breaker', False),
                status.get('consecutive_errors', 0)
            )
            db.render_positions(
                status.get('portfolio', {}).get('open_positions', {})
            )
            db.render_system_health(
                status.get('mt5_connected', False),
                datetime.now()
            )

            # Online Learning
            try:
                from meta_ai.online_learning import ol_manager
                db.render_online_learning(ol_manager.get_stats())
            except Exception:
                pass

        # ── Auto-Refresh كل 30 ثانية ───────────────────────
        st.caption('🔄 Auto-refresh every 30 seconds')
        _time.sleep(30)
        st.rerun()


dashboard = TradingDashboard()


if __name__ == '__main__':
    TradingDashboard.run_live_dashboard()
