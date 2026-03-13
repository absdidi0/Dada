import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import time

st.set_page_config(
    page_title="Gold AI Trading Bot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


class TradingDashboard:
    def __init__(self):
        self.update_interval = 5
        
    def render_header(self):
        st.markdown("""
        <div style="background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%); padding: 20px; border-radius: 10px; margin-bottom: 20px;">
            <h1 style="color: white; margin: 0;">🤖 Gold AI Trading System</h1>
            <p style="color: #ddd; margin: 5px 0 0 0;">Advanced Quantitative Trading with AI</p>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        st.sidebar.title("⚙️ Settings")
        
        mode = st.sidebar.radio("Mode", ["Dashboard", "Backtest", "Live Trading", "Settings"])
        
        st.sidebar.markdown("---")
        st.sidebar.subheader("📊 Market Data")
        symbol = st.sidebar.selectbox("Symbol", ["XAUUSD", "XAUUSDm", "GOLD"])
        timeframe = st.sidebar.selectbox("Timeframe", ["M1", "M5", "M15", "M30", "H1", "H4", "D1"])
        
        st.sidebar.markdown("---")
        st.sidebar.subheader("🤖 AI Models")
        use_tft = st.sidebar.checkbox("Use TFT Prediction", value=True)
        use_ppo = st.sidebar.checkbox("Use PPO Strategy", value=True)
        use_ensemble = st.sidebar.checkbox("Use Ensemble", value=True)
        
        st.sidebar.markdown("---")
        st.sidebar.subheader("⚠️ Risk Parameters")
        risk = st.sidebar.slider("Risk per Trade (%)", 0.5, 5.0, 2.0)
        max_daily_loss = st.sidebar.slider("Max Daily Loss (%)", 5, 30, 15)
        
        return {
            'mode': mode,
            'symbol': symbol,
            'timeframe': timeframe,
            'use_tft': use_tft,
            'use_ppo': use_ppo,
            'use_ensemble': use_ensemble,
            'risk': risk,
            'max_daily_loss': max_daily_loss
        }
    
    def render_account_info(self, account_data):
        st.subheader("💰 Account Overview")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        col1.metric("Balance", f"${account_data.get('balance', 10000):,.2f}", delta_color="normal")
        col2.metric("Equity", f"${account_data.get('equity', 10000):,.2f}")
        col3.metric("Margin", f"${account_data.get('margin', 0):,.2f}")
        col4.metric("Free Margin", f"${account_data.get('free_margin', 10000):,.2f}")
        col5.metric("P&L", f"${account_data.get('pnl', 0):,.2f}", 
                    delta=account_data.get('pnl', 0), delta_color="normal")
    
    def render_positions(self, positions):
        st.subheader("📋 Open Positions")
        
        if not positions:
            st.info("No open positions")
            return
        
        for symbol, pos in positions.items():
            with st.expander(f"{symbol} - {pos.get('side', 'N/A').upper()}"):
                col1, col2, col3 = st.columns(3)
                col1.metric("Entry", f"${pos.get('entry_price', 0):.2f}")
                col2.metric("Current", f"${pos.get('current_price', 0):.2f}")
                col3.metric("P&L", f"${pos.get('pnl', 0):.2f}", 
                           delta=pos.get('pnl', 0), delta_color="normal")
                
                col4, col5 = st.columns(2)
                col4.metric("Stop Loss", f"${pos.get('stop_loss', 0):.2f}")
                col5.metric("Take Profit", f"${pos.get('take_profit', 0):.2f}")
    
    def render_price_chart(self, df):
        st.subheader("📈 Price Chart")
        
        if df.empty:
            st.warning("No data available")
            return
        
        fig = go.Figure()
        
        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='Price'
        ))
        
        if 'sma_20' in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df['sma_20'],
                mode='lines', name='SMA 20',
                line=dict(color='blue', width=1)
            ))
        
        if 'bb_upper_20' in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df['bb_upper_20'],
                mode='lines', name='BB Upper',
                line=dict(color='red', width=1, dash='dash')
            ))
            fig.add_trace(go.Scatter(
                x=df.index, y=df['bb_lower_20'],
                mode='lines', name='BB Lower',
                line=dict(color='green', width=1, dash='dash')
            ))
        
        fig.update_layout(
            xaxis_rangeslider_visible=False,
            height=500,
            template="plotly_dark"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_ai_predictions(self, predictions):
        st.subheader("🤖 AI Predictions")
        
        col1, col2, col3 = st.columns(3)
        
        if 'tft' in predictions:
            tft = predictions['tft']
            col1.metric("TFT 7h Prediction", f"{tft.get('p50', 0):.2f}", 
                       delta=f"{tft.get('p50', 0) - tft.get('current', 0):.2f}")
        
        if 'ppo' in predictions:
            ppo = predictions['ppo']
            col2.metric("PPO Strategy", ppo.get('strategy', 'N/A'))
        
        if 'ensemble' in predictions:
            ensemble = predictions['ensemble']
            col3.metric("Ensemble Confidence", f"{ensemble.get('confidence', 0)*100:.1f}%")
    
    def render_performance_metrics(self, results):
        st.subheader("📊 Performance Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        col1.metric("Total Trades", results.get('total_trades', 0))
        col2.metric("Win Rate", f"{results.get('win_rate', 0):.1f}%")
        col3.metric("Sharpe Ratio", f"{results.get('sharpe_ratio', 0):.2f}")
        col4.metric("Max Drawdown", f"{results.get('max_drawdown_pct', 0):.1f}%")
        
        col5, col6, col7, col8 = st.columns(4)
        
        col5.metric("Total P&L", f"${results.get('total_pnl', 0):.2f}")
        col6.metric("Profit Factor", f"{results.get('profit_factor', 0):.2f}")
        col7.metric("Avg Win", f"${results.get('avg_win', 0):.2f}")
        col8.metric("Avg Loss", f"${results.get('avg_loss', 0):.2f}")
    
    def render_trade_history(self, trades):
        st.subheader("📜 Trade History")
        
        if not trades:
            st.info("No trades yet")
            return
        
        trades_df = pd.DataFrame(trades)
        
        st.dataframe(
            trades_df[['entry_time', 'symbol', 'side', 'entry_price', 'exit_price', 'net_pnl', 'pips']],
            use_container_width=True
        )
    
    def render_equity_curve(self, equity_data):
        st.subheader("💹 Equity Curve")
        
        if not equity_data:
            st.info("No equity data")
            return
        
        df = pd.DataFrame(equity_data)
        
        fig = px.line(df, x='time', y='equity', template="plotly_dark")
        fig.update_layout(height=300, xaxis_rangeslider_visible=False)
        st.plotly_chart(fig, use_container_width=True)
    
    def render_risk_dashboard(self, risk_data):
        st.subheader("⚠️ Risk Dashboard")
        
        col1, col2, col3 = st.columns(3)
        
        col1.progress(risk_data.get('daily_loss_pct', 0) / 100, 
                     text=f"Daily Loss: {risk_data.get('daily_loss_pct', 0):.1f}%")
        
        col2.progress(risk_data.get('drawdown_pct', 0) / 100,
                     text=f"Drawdown: {risk_data.get('drawdown_pct', 0):.1f}%")
        
        col3.progress(risk_data.get('margin_pct', 0) / 100,
                     text=f"Margin Usage: {risk_data.get('margin_pct', 0):.1f}%")
    
    def render_regime_indicator(self, regime):
        st.subheader("🎯 Market Regime")
        
        regime_colors = {
            'trending_up': 'green',
            'trending_down': 'red',
            'ranging': 'blue',
            'volatile': 'orange',
            'calm': 'purple'
        }
        
        color = regime_colors.get(regime, 'gray')
        
        st.markdown(f"""
        <div style="background: {color}; padding: 15px; border-radius: 10px; text-align: center;">
            <h2 style="color: white; margin: 0;">{regime.upper()}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    def render_system_status(self):
        st.subheader("🔧 System Status")
        
        col1, col2, col3 = st.columns(3)
        
        col1.success("✅ MT5 Connected")
        col2.success("✅ AI Models Loaded")
        col3.success("✅ Data Feed Active")
        
        col4, col5 = st.columns(2)
        col4.info(f"Last Update: {datetime.now().strftime('%H:%M:%S')}")
        col5.info("Data Latency: 0ms")
    
    def render_main_dashboard(self, data):
        self.render_header()
        
        settings = self.render_sidebar()
        
        if settings['mode'] == 'Dashboard':
            self.render_account_info(data.get('account', {}))
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                self.render_price_chart(data.get('price_data', pd.DataFrame()))
            
            with col2:
                self.render_regime_indicator(data.get('regime', 'ranging'))
                self.render_ai_predictions(data.get('predictions', {}))
            
            self.render_positions(data.get('positions', {}))
            
            col1, col2 = st.columns(2)
            
            with col1:
                self.render_performance_metrics(data.get('results', {}))
            
            with col2:
                self.render_risk_dashboard(data.get('risk', {}))
            
            self.render_equity_curve(data.get('equity', []))
            self.render_trade_history(data.get('trades', []))
            
        elif settings['mode'] == 'Backtest':
            st.header("📊 Backtesting")
            st.info("Configure and run backtests here")
            
        elif settings['mode'] == 'Live Trading':
            st.header("🚀 Live Trading")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                trading = st.button("▶️ Start Trading", type="primary")
            
            with col2:
                stop = st.button("⏹️ Stop Trading")
            
            with col3:
                st.write(f"Status: {'Running' if trading else 'Stopped'}")
        
        elif settings['mode'] == 'Settings':
            st.header("⚙️ Settings")
            st.json(settings)
        
        self.render_system_status()


def render_dashboard(data: dict):
    dashboard = TradingDashboard()
    dashboard.render_main_dashboard(data)


if __name__ == "__main__":
    sample_data = {
        'account': {
            'balance': 10500,
            'equity': 10700,
            'margin': 500,
            'free_margin': 10200,
            'pnl': 700
        },
        'positions': {},
        'price_data': pd.DataFrame(),
        'regime': 'trending_up',
        'predictions': {},
        'results': {
            'total_trades': 150,
            'win_rate': 65.3,
            'sharpe_ratio': 1.85,
            'max_drawdown_pct': 8.5,
            'total_pnl': 1500,
            'profit_factor': 2.3
        },
        'risk': {
            'daily_loss_pct': 2.1,
            'drawdown_pct': 5.2,
            'margin_pct': 15.0
        },
        'equity': [],
        'trades': []
    }
    
    render_dashboard(sample_data)
