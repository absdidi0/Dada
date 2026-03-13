import pandas as pd
from typing import List, Dict, Optional
from alpha.scanner import scanner, alpha_generator
from alpha.genetic_programming import gp
from utils.logger import get_logger

logger = get_logger(__name__)


class MiningEngine:
    def __init__(self):
        self.alphas = {}
        self.best_alphas = []
    
    def discover_alphas(self, df: pd.DataFrame, min_ic: float = 0.02) -> pd.DataFrame:
        logger.info("Starting alpha discovery...")
        
        df = alpha_generator.generate_basic_alphas(df)
        
        valid_alphas = scanner.scan_alphas(df, min_ic=min_ic)
        
        self.best_alphas = valid_alphas.head(20).to_dict('records')
        
        logger.info(f"Discovered {len(self.best_alphas)} alphas")
        
        return valid_alphas
    
    def generate_alphas(self, df: pd.DataFrame, n_generations: int = 20) -> List[str]:
        logger.info("Generating alphas with genetic programming...")
        
        gp.generations = n_generations
        expressions = gp.evolve(df)
        
        return expressions
    
    def get_best_alpha(self) -> Optional[Dict]:
        if self.best_alphas:
            return self.best_alphas[0]
        return None
    
    def get_all_alphas(self) -> List[Dict]:
        return self.best_alphas
    
    def save_alphas(self, filepath: str):
        import json
        with open(filepath, 'w') as f:
            json.dump(self.best_alphas, f, indent=2)
        logger.info(f"Saved {len(self.best_alphas)} alphas to {filepath}")
    
    def load_alphas(self, filepath: str):
        import json
        with open(filepath, 'r') as f:
            self.best_alphas = json.load(f)
        logger.info(f"Loaded {len(self.best_alphas)} alphas from {filepath}")


mining_engine = MiningEngine()
