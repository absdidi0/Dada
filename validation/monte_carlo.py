import pandas as pd
import numpy as np
from typing import List, Dict
from utils.logger import get_logger

logger = get_logger(__name__)


class MonteCarloSimulation:
    def __init__(self, n_simulations: int = 1000):
        self.n_simulations = n_simulations
    
    def simulate_returns(self, returns: pd.Series, n_days: int = 252) -> np.ndarray:
        mean = returns.mean()
        std = returns.std()
        
        simulations = np.random.normal(mean, std, (self.n_simulations, n_days))
        
        return simulations
    
    def calculate_var(self, returns: pd.Series, confidence: float = 0.95) -> float:
        sorted_returns = np.sort(returns.values)
        index = int((1 - confidence) * len(sorted_returns))
        return sorted_returns[index]
    
    def calculate_cvar(self, returns: pd.Series, confidence: float = 0.95) -> float:
        var = self.calculate_var(returns, confidence)
        return returns[returns <= var].mean()
    
    def run_simulation(self, returns: pd.Series, n_days: int = 252,
                      initial_capital: float = 10000) -> Dict:
        simulations = self.simulate_returns(returns, n_days)
        
        cumulative = np.cumprod(1 + simulations, axis=1)
        final_values = cumulative[:, -1] * initial_capital
        
        percentiles = {
            'p5': np.percentile(final_values, 5),
            'p25': np.percentile(final_values, 25),
            'p50': np.percentile(final_values, 50),
            'p75': np.percentile(final_values, 75),
            'p95': np.percentile(final_values, 95),
        }
        
        var_95 = self.calculate_var(returns, 0.95) * initial_capital
        cvar_95 = self.calculate_cvar(returns, 0.95) * initial_capital
        
        return {
            'percentiles': percentiles,
            'var_95': var_95,
            'cvar_95': cvar_95,
            'probability_of_loss': (final_values < initial_capital).mean(),
            'expected_return': final_values.mean() - initial_capital,
        }
    
    def apply_slippage(self, returns: pd.Series, slippage_pct: float = 0.0002) -> pd.Series:
        return returns - np.sign(returns) * slippage_pct


monte_carlo = MonteCarloSimulation()
