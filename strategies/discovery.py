import pandas as pd
from typing import List, Dict, Optional
from alpha.scanner import scanner
from strategies.templates import generate_signal, STRATEGY_REGISTRY
from features.factory import create_features
from utils.logger import get_logger

logger = get_logger(__name__)


class StrategyDiscovery:
    def __init__(self):
        self.discovered_strategies = []
    
    def alpha_to_strategy(self, alpha: Dict, df: pd.DataFrame) -> Dict:
        feature = alpha.get('feature', '')
        ic = alpha.get('ic', 0)
        
        df['alpha_signal'] = df[feature].shift(1)
        
        strategy = {
            'name': f"alpha_{feature}",
            'signal_column': 'alpha_signal',
            'ic': ic,
            'source': 'alpha',
        }
        
        return strategy
    
    def template_to_strategy(self, template_name: str, params: Dict = None) -> Dict:
        strategy = {
            'name': f"{template_name}_strategy",
            'template': template_name,
            'params': params or {},
            'source': 'template',
        }
        
        return strategy
    
    def discover_strategies(self, df: pd.DataFrame, top_n: int = 10) -> List[Dict]:
        logger.info("Discovering strategies from alphas...")
        
        df_features = create_features(df)
        
        feature_cols = [col for col in df_features.columns 
                       if col.startswith(('sma_', 'ema_', 'rsi', 'macd', 'atr', 'bb_'))]
        
        ranked = scanner.rank_features(df_features, feature_cols)
        
        strategies = []
        
        for i, row in ranked.head(top_n).iterrows():
            strategy = self.alpha_to_strategy(row.to_dict(), df_features)
            strategies.append(strategy)
        
        for template_name in STRATEGY_REGISTRY.keys():
            strategy = self.template_to_strategy(template_name)
            strategies.append(strategy)
        
        self.discovered_strategies = strategies
        
        logger.info(f"Discovered {len(strategies)} strategies")
        
        return strategies
    
    def get_strategy_signal(self, df: pd.DataFrame, strategy: Dict) -> pd.Series:
        if strategy.get('source') == 'alpha':
            return df[strategy['signal_column']]
        
        return generate_signal(df, strategy['template'], strategy.get('params'))
    
    def get_all_strategies(self) -> List[Dict]:
        return self.discovered_strategies


discovery = StrategyDiscovery()
