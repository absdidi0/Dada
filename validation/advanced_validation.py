import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from utils.logger import get_logger

logger = get_logger(__name__)


class SlippageSimulator:
    def __init__(self, base_slippage: float = 0.0002):
        self.base_slippage = base_slippage
    
    def apply_slippage(self, returns: pd.Series, 
                      slippage_pct: float = None) -> pd.Series:
        if slippage_pct is None:
            slippage_pct = self.base_slippage
        
        slippage = np.abs(np.random.normal(slippage_pct, slippage_pct/4, len(returns)))
        
        adjusted_returns = returns - np.sign(returns) * slippage
        
        return adjusted_returns
    
    def apply_market_impact(self, returns: pd.Series, 
                          volume: pd.Series = None) -> pd.Series:
        if volume is None:
            return returns
        
        volume_ratio = volume / volume.rolling(20).mean()
        
        impact = np.sign(returns) * volume_ratio * 0.0001
        
        return returns - impact
    
    def simulate_realistic(self, returns: pd.Series, 
                         slippage: float = 0.0002,
                         commission: float = 0.0001,
                         spread: float = 0.0001) -> pd.Series:
        total_cost = slippage + commission + spread
        
        adjusted = returns - np.sign(returns) * total_cost
        
        return adjusted


class StressTestSimulator:
    def __init__(self):
        self.scenarios = {}
    
    def add_scenario(self, name: str, shock_params: Dict):
        self.scenarios[name] = shock_params
    
    def apply_gap_down(self, prices: pd.Series, gap_pct: float = 0.02) -> pd.Series:
        gap_idx = np.random.randint(10, len(prices) - 10)
        
        shocked = prices.copy()
        shocked.iloc[gap_idx:] = shocked.iloc[gap_idx:] * (1 - gap_pct)
        
        return shocked
    
    def apply_flash_crash(self, prices: pd.Series, crash_pct: float = 0.05) -> pd.Series:
        crash_idx = np.random.randint(20, len(prices) - 20)
        
        shocked = prices.copy()
        
        for i in range(crash_idx, min(crash_idx + 5, len(prices))):
            shocked.iloc[i] = shocked.iloc[i-1] * (1 - crash_pct/5)
        
        return shocked
    
    def apply_volatility_spike(self, returns: pd.Series, multiplier: float = 3.0) -> pd.Series:
        vol = returns.rolling(20).std()
        
        spike = np.random.random(len(returns)) > 0.95
        
        shocked_returns = returns.copy()
        shocked_returns[spike] = returns[spike] * multiplier
        
        return shocked_returns
    
    def apply_liquidity_crisis(self, returns: pd.Series) -> pd.Series:
        liquidity_factor = 0.001
        
        shocked = returns - np.sign(returns) * liquidity_factor
        
        return shocked
    
    def run_stress_test(self, returns: pd.Series, 
                       scenario: str = 'all') -> Dict:
        results = {}
        
        if scenario == 'all' or scenario == 'gap':
            gap_returns = self.apply_gap_down(
                (1 + returns).cumprod(), 0.02
            ).pct_change().fillna(0)
            results['gap_down_2%'] = self._analyze_stress(gap_returns)
        
        if scenario == 'all' or scenario == 'crash':
            crash_returns = self.apply_flash_crash(
                (1 + returns).cumprod(), 0.05
            ).pct_change().fillna(0)
            results['flash_crash_5%'] = self._analyze_stress(crash_returns)
        
        if scenario == 'all' or scenario == 'volatility':
            vol_returns = self.apply_volatility_spike(returns, 3.0)
            results['volatility_spike'] = self._analyze_stress(vol_returns)
        
        if scenario == 'all' or scenario == 'liquidity':
            liq_returns = self.apply_liquidity_crisis(returns)
            results['liquidity_crisis'] = self._analyze_stress(liq_returns)
        
        return results
    
    def _analyze_stress(self, returns: pd.Series) -> Dict:
        total_return = (1 + returns).prod() - 1
        
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_dd = drawdown.min()
        
        sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0
        
        return {
            'total_return': total_return,
            'max_drawdown': max_dd,
            'sharpe': sharpe,
            'volatility': returns.std() * np.sqrt(252)
        }


class MonteCarloAdvanced:
    def __init__(self, n_simulations: int = 10000):
        self.n_simulations = n_simulations
    
    def simulate_paths(self, returns: pd.Series, 
                      n_days: int = 252,
                      initial_capital: float = 10000) -> np.ndarray:
        mu = returns.mean()
        sigma = returns.std()
        
        dt = 1 / 252
        
        paths = np.zeros((self.n_simulations, n_days + 1))
        paths[:, 0] = initial_capital
        
        for t in range(1, n_days + 1):
            z = np.random.standard_normal(self.n_simulations)
            paths[:, t] = paths[:, t-1] * np.exp(
                (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
            )
        
        return paths
    
    def calculate_var_cvar(self, returns: pd.Series, 
                          confidence: float = 0.95) -> Dict:
        sorted_returns = np.sort(returns.values)
        
        var_index = int((1 - confidence) * len(sorted_returns))
        var = sorted_returns[var_index]
        
        cvar = sorted_returns[:var_index].mean()
        
        return {
            'var': var,
            'cvar': cvar,
            'var_percentile': var * 100,
            'cvar_percentile': cvar * 100
        }
    
    def calculate_optimal_kelly(self, returns: pd.Series) -> float:
        win_rate = (returns > 0).mean()
        
        avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
        avg_loss = abs(returns[returns < 0].mean()) if (returns < 0).any() else 1
        
        if avg_loss == 0:
            return 0
        
        win_loss_ratio = avg_win / avg_loss
        
        kelly = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio
        
        return max(0, min(kelly, 0.25))
    
    def run_full_analysis(self, returns: pd.Series,
                         initial_capital: float = 10000) -> Dict:
        paths = self.simulate_paths(returns, 252, initial_capital)
        
        final_values = paths[:, -1]
        
        var_cvar = self.calculate_var_cvar(returns)
        
        kelly = self.calculate_optimal_kelly(returns)
        
        percentiles = {
            'p1': np.percentile(final_values, 1),
            'p5': np.percentile(final_values, 5),
            'p10': np.percentile(final_values, 10),
            'p25': np.percentile(final_values, 25),
            'p50': np.percentile(final_values, 50),
            'p75': np.percentile(final_values, 75),
            'p90': np.percentile(final_values, 90),
            'p95': np.percentile(final_values, 95),
            'p99': np.percentile(final_values, 99),
        }
        
        return {
            'percentiles': percentiles,
            'var_cvar': var_cvar,
            'kelly_fraction': kelly,
            'half_kelly': kelly / 2,
            'quarter_kelly': kelly / 4,
            'probability_of_ruin': (final_values < initial_capital * 0.5).mean(),
            'expected_return': final_values.mean() - initial_capital,
            'return_std': final_values.std(),
        }


slippage_simulator = SlippageSimulator()
stress_tester = StressTestSimulator()
monte_carlo_advanced = MonteCarloAdvanced()
