import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable
from datetime import datetime
import json
from utils.logger import get_logger

logger = get_logger(__name__)


class AutoOptimizer:
    def __init__(self, n_trials: int = 100, timeout: int = 3600):
        self.n_trials = n_trials
        self.timeout = timeout
        self.study = None
        self.best_params = {}
        self.optimization_history = []
    
    def optimize_strategy_params(self, df: pd.DataFrame, 
                                strategy_func: Callable,
                                param_space: Dict) -> Dict:
        logger.info(f"Starting optimization with {self.n_trials} trials...")
        
        try:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            
            def objective(trial):
                params = {}
                
                for param_name, param_config in param_space.items():
                    param_type = param_config.get('type', 'uniform')
                    
                    if param_type == 'categorical':
                        params[param_name] = trial.suggest_categorical(
                            param_name, param_config['choices']
                        )
                    elif param_type == 'int':
                        params[param_name] = trial.suggest_int(
                            param_name, 
                            param_config['min'], 
                            param_config['max']
                        )
                    elif param_type == 'float':
                        params[param_name] = trial.suggest_float(
                            param_name,
                            param_config['min'],
                            param_config['max'],
                            log=param_config.get('log', False)
                        )
                
                try:
                    signal = strategy_func(df, params)
                    
                    returns = df['close'].pct_change() * signal.shift(1)
                    returns = returns.dropna()
                    
                    if len(returns) < 10:
                        return -999
                    
                    sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else -999
                    
                    win_rate = (returns > 0).mean()
                    
                    cumulative = (1 + returns).cumprod()
                    running_max = cumulative.expanding().max()
                    drawdown = (cumulative - running_max) / running_max
                    max_dd = abs(drawdown.min())
                    
                    if max_dd > 0.5:
                        sharpe *= 0.5
                    
                    fitness = sharpe * (1 + win_rate) / 2
                    
                    return fitness
                    
                except Exception as e:
                    logger.warning(f"Trial failed: {e}")
                    return -999
            
            self.study = optuna.create_study(direction='maximize')
            self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
            
            self.best_params = self.study.best_params
            self.optimization_history = [
                {'trial': t.number, 'value': t.value, 'params': t.params}
                for t in self.study.trials
            ]
            
            logger.info(f"Best params: {self.best_params}")
            logger.info(f"Best value: {self.study.best_value:.4f}")
            
            return self.best_params
            
        except ImportError:
            logger.warning("Optuna not installed, using grid search")
            return self._grid_search(df, strategy_func, param_space)
    
    def _grid_search(self, df: pd.DataFrame,
                   strategy_func: Callable,
                   param_space: Dict) -> Dict:
        logger.info("Running grid search...")
        
        best_score = -999
        best_params = {}
        
        import itertools
        
        keys = list(param_space.keys())
        values = []
        
        for key in keys:
            config = param_space[key]
            if config.get('type') == 'categorical':
                values.append(config['choices'])
            elif config.get('type') == 'int':
                values.append(range(config['min'], config['max'] + 1))
            elif config.get('type') == 'float':
                values.append(np.linspace(config['min'], config['max'], 5))
        
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            
            try:
                signal = strategy_func(df, params)
                returns = df['close'].pct_change() * signal.shift(1)
                returns = returns.dropna()
                
                if len(returns) < 10:
                    continue
                
                sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else -999
                
                if sharpe > best_score:
                    best_score = sharpe
                    best_params = params
                    
            except Exception as e:
                continue
        
        self.best_params = best_params
        logger.info(f"Grid search best params: {best_params}, score: {best_score:.4f}")
        
        return best_params
    
    def optimize_risk_params(self, df: pd.DataFrame,
                           risk_func: Callable,
                           param_space: Dict) -> Dict:
        logger.info("Optimizing risk parameters...")
        
        return self.optimize_strategy_params(df, risk_func, param_space)
    
    def optimize_hmm_params(self, df: pd.DataFrame, 
                           param_space: Dict) -> Dict:
        logger.info("Optimizing HMM parameters...")
        
        best_score = -999
        best_params = {}
        
        for n_states in param_space.get('n_states', [3, 4, 5]):
            for cov_type in param_space.get('covariance_type', ['full', 'tied', 'diag']):
                params = {'n_states': n_states, 'covariance_type': cov_type}
                
                try:
                    from sklearn.mixture import GaussianMixture
                    
                    from meta_ai.hmm_regime import HiddenMarkovModel
                    hmm = HiddenMarkovModel(n_states=n_states)
                    hmm.fit(df)
                    
                    states = hmm.predict(df)
                    
                    from sklearn.metrics import silhouette_score
                    
                    X = df[['close', 'volume']].fillna(0).values
                    score = silhouette_score(X, states)
                    
                    if score > best_score:
                        best_score = score
                        best_params = params
                        
                except Exception as e:
                    continue
        
        self.best_params = best_params
        return best_params
    
    def optimize_ensemble_weights(self, predictions: pd.DataFrame,
                                actual: pd.Series) -> Dict:
        logger.info("Optimizing ensemble weights...")
        
        from scipy.optimize import minimize
        
        n_models = len(predictions.columns)
        
        def objective(weights):
            weights = np.abs(weights)
            weights = weights / weights.sum()
            
            weighted_pred = (predictions.values * weights).sum(axis=1)
            
            mse = np.mean((weighted_pred - actual.values) ** 2)
            
            return mse
        
        initial_weights = np.ones(n_models) / n_models
        
        result = minimize(
            objective,
            initial_weights,
            method='Nelder-Mead',
            options={'maxiter': 1000}
        )
        
        optimal_weights = np.abs(result.x)
        optimal_weights = optimal_weights / optimal_weights.sum()
        
        weights_dict = {
            col: float(w) 
            for col, w in zip(predictions.columns, optimal_weights)
        }
        
        return weights_dict
    
    def save_results(self, filepath: str):
        results = {
            'best_params': self.best_params,
            'optimization_history': self.optimization_history,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Optimization results saved to {filepath}")
    
    def load_results(self, filepath: str):
        with open(filepath, 'r') as f:
            results = json.load(f)
        
        self.best_params = results.get('best_params', {})
        self.optimization_history = results.get('optimization_history', [])
        
        logger.info(f"Loaded {len(self.optimization_history)} trials from {filepath}")


class ParameterSensitivityAnalyzer:
    def __init__(self):
        self.results = {}
    
    def analyze(self, df: pd.DataFrame, 
                strategy_func: Callable,
                param_name: str,
                param_range: List) -> pd.DataFrame:
        logger.info(f"Analyzing sensitivity for {param_name}...")
        
        results = []
        
        for value in param_range:
            params = {param_name: value}
            
            try:
                signal = strategy_func(df, params)
                returns = df['close'].pct_change() * signal.shift(1)
                returns = returns.dropna()
                
                sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0
                win_rate = (returns > 0).mean()
                max_dd = self._max_drawdown(returns)
                
                results.append({
                    'param_value': value,
                    'sharpe': sharpe,
                    'win_rate': win_rate,
                    'max_drawdown': max_dd,
                    'n_trades': len(returns)
                })
                
            except Exception as e:
                logger.warning(f"Failed for {param_name}={value}: {e}")
        
        results_df = pd.DataFrame(results)
        self.results[param_name] = results_df
        
        return results_df
    
    def _max_drawdown(self, returns: pd.Series) -> float:
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return abs(drawdown.min())
    
    def plot_sensitivity(self, param_name: str):
        if param_name not in self.results:
            logger.warning(f"No results for {param_name}")
            return
        
        df = self.results[param_name]
        
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 1, figsize=(10, 8))
        
        axes[0].plot(df['param_value'], df['sharpe'], 'b-o')
        axes[0].set_xlabel(param_name)
        axes[0].set_ylabel('Sharpe Ratio')
        axes[0].set_title(f'Sharpe vs {param_name}')
        axes[0].grid(True)
        
        axes[1].plot(df['param_value'], df['max_drawdown'], 'r-o')
        axes[1].set_xlabel(param_name)
        axes[1].set_ylabel('Max Drawdown')
        axes[1].set_title(f'Max DD vs {param_name}')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f'sensitivity_{param_name}.png')
        logger.info(f"Saved sensitivity plot for {param_name}")


auto_optimizer = AutoOptimizer()
sensitivity_analyzer = ParameterSensitivityAnalyzer()
