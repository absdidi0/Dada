import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
from datetime import datetime
from utils.logger import get_logger

logger = get_logger(__name__)


class BacktestAnalyzer:
    @staticmethod
    def calculate_metrics(returns: pd.Series, trades: List[Dict] = None) -> Dict:
        if len(returns) == 0:
            return {}
        
        total_return = (1 + returns).prod() - 1
        
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        
        sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0
        
        sortino = BacktestAnalyzer._sortino_ratio(returns)
        
        max_dd = BacktestAnalyzer._max_drawdown(returns)
        
        calmar = annual_return / abs(max_dd) if max_dd != 0 else 0
        
        win_rate = (returns > 0).sum() / (returns != 0).sum() if (returns != 0).sum() > 0 else 0
        
        profit_factor = BacktestAnalyzer._profit_factor(returns)
        
        avg_trade = returns.mean()
        std_trade = returns.std()
        
        n_trades = len(returns[returns != 0])
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_dd,
            'calmar_ratio': calmar,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'avg_trade': avg_trade,
            'std_trade': std_trade,
            'n_trades': n_trades,
        }
    
    @staticmethod
    def _sortino_ratio(returns: pd.Series, target_return: float = 0) -> float:
        downside_returns = returns[returns < target_return]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0
        
        return np.sqrt(252) * (returns.mean() - target_return) / downside_returns.std()
    
    @staticmethod
    def _max_drawdown(returns: pd.Series) -> float:
        equity = (1 + returns).cumprod()
        running_max = equity.expanding().max()
        drawdown = (equity - running_max) / running_max
        return drawdown.min()
    
    @staticmethod
    def _profit_factor(returns: pd.Series) -> float:
        gross_profit = returns[returns > 0].sum()
        gross_loss = abs(returns[returns < 0].sum())
        
        return gross_profit / gross_loss if gross_loss != 0 else 0
    
    @staticmethod
    def analyze_trades(trades: List[Dict]) -> Dict:
        if not trades:
            return {}
        
        df = pd.DataFrame(trades)
        
        return {
            'total_trades': len(trades),
            'winning_trades': (df['pnl'] > 0).sum(),
            'losing_trades': (df['pnl'] < 0).sum(),
            'win_rate': (df['pnl'] > 0).mean(),
            'avg_win': df[df['pnl'] > 0]['pnl'].mean() if (df['pnl'] > 0).any() else 0,
            'avg_loss': df[df['pnl'] < 0]['pnl'].mean() if (df['pnl'] < 0).any() else 0,
            'largest_win': df['pnl'].max(),
            'largest_loss': df['pnl'].min(),
            'avg_holding_period': (pd.to_datetime(df['exit_time']) - 
                                   pd.to_datetime(df['entry_time'])).mean(),
        }
    
    @staticmethod
    def generate_report(backtest_results: Dict) -> str:
        metrics = backtest_results.get('metrics', {})
        
        report = f"""
=== Backtest Report: {backtest_results.get('strategy_name', 'Unknown')} ===

📊 Performance Metrics:
- Total Return: {metrics.get('total_return', 0)*100:.2f}%
- Annual Return: {metrics.get('annual_return', 0)*100:.2f}%
- Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}
- Sortino Ratio: {metrics.get('sortino_ratio', 0):.2f}
- Max Drawdown: {metrics.get('max_drawdown', 0)*100:.2f}%
- Calmar Ratio: {metrics.get('calmar_ratio', 0):.2f}

📈 Trade Statistics:
- Win Rate: {metrics.get('win_rate', 0)*100:.2f}%
- Profit Factor: {metrics.get('profit_factor', 0):.2f}
- Number of Trades: {metrics.get('n_trades', 0)}
- Average Trade: {metrics.get('avg_trade', 0)*100:.2f}%
"""
        
        if 'trade_analysis' in backtest_results:
            ta = backtest_results['trade_analysis']
            report += f"""
🎯 Trade Analysis:
- Winning Trades: {ta.get('winning_trades', 0)}
- Losing Trades: {ta.get('losing_trades', 0)}
- Average Win: {ta.get('avg_win', 0)*100:.2f}%
- Average Loss: {ta.get('avg_loss', 0)*100:.2f}%
- Largest Win: {ta.get('largest_win', 0)*100:.2f}%
- Largest Loss: {ta.get('largest_loss', 0)*100:.2f}%
"""
        
        return report
    
    @staticmethod
    def plot_results(backtest_results: Dict, save_path: str = None):
        equity_curve = backtest_results.get('equity_curve', [])
        
        if not equity_curve:
            logger.warning("No equity curve to plot")
            return
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        equity_series = pd.Series(equity_curve)
        
        axes[0].plot(equity_series)
        axes[0].set_title('Equity Curve')
        axes[0].set_ylabel('Capital')
        axes[0].grid(True)
        
        returns = backtest_results.get('returns', [])
        if returns:
            returns_series = pd.Series(returns).dropna()
            axes[1].bar(range(len(returns_series)), returns_series)
            axes[1].set_title('Returns')
            axes[1].set_ylabel('Return')
            axes[1].axhline(y=0, color='r', linestyle='--')
            axes[1].grid(True)
        
        if backtest_results.get('trades'):
            df = pd.DataFrame(backtest_results['trades'])
            df['cumulative'] = df['pnl'].cumsum()
            axes[2].plot(df['cumulative'])
            axes[2].set_title('Cumulative P&L')
            axes[2].set_ylabel('P&L')
            axes[2].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Plot saved to {save_path}")
        
        return fig


analyzer = BacktestAnalyzer()
