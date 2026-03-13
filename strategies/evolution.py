import random
import pandas as pd
import numpy as np
from typing import List, Dict, Callable
from utils.logger import get_logger

logger = get_logger(__name__)


class StrategyEvolution:
    def __init__(self, population_size: int = 20, generations: int = 30,
                 mutation_rate: float = 0.2, crossover_rate: float = 0.5):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.population = []
    
    def create_individual(self) -> Dict:
        strategies = ['trend', 'reversion', 'breakout', 'momentum', 'scalping']
        
        return {
            'strategy_type': random.choice(strategies),
            'params': {
                'fast_ma': random.choice([5, 9, 10, 12]),
                'slow_ma': random.choice([13, 20, 21, 26]),
                'rsi_period': random.choice([7, 14, 21]),
                'atr_period': random.choice([10, 14, 21]),
            },
            'weight': random.uniform(0.5, 1.0),
        }
    
    def evaluate_individual(self, individual: Dict, df: pd.DataFrame) -> float:
        from strategies.templates import generate_signal
        
        try:
            signal = generate_signal(df, individual['strategy_type'], individual['params'])
            
            returns = df['close'].pct_change() * signal.shift(1)
            
            sharpe = np.sqrt(252) * returns.mean() / returns.std() if returns.std() > 0 else 0
            
            win_rate = (returns > 0).sum() / (returns != 0).sum() if (returns != 0).sum() > 0 else 0
            
            max_dd = self._calculate_max_drawdown(returns)
            
            fitness = sharpe * individual['weight']
            
            if max_dd > 0.3:
                fitness *= 0.5
            
            return fitness
            
        except Exception as e:
            logger.warning(f"Error evaluating individual: {e}")
            return -999
    
    def _calculate_max_drawdown(self, returns: pd.Series) -> float:
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return abs(drawdown.min())
    
    def crossover(self, parent1: Dict, parent2: Dict) -> tuple:
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        child1 = {
            'strategy_type': random.choice([parent1['strategy_type'], parent2['strategy_type']]),
            'params': {**parent1['params'], **parent2['params']},
            'weight': (parent1['weight'] + parent2['weight']) / 2,
        }
        
        child2 = {
            'strategy_type': random.choice([parent1['strategy_type'], parent2['strategy_type']]),
            'params': {**parent2['params'], **parent1['params']},
            'weight': (parent1['weight'] + parent2['weight']) / 2,
        }
        
        return child1, child2
    
    def mutate(self, individual: Dict) -> Dict:
        if random.random() < self.mutation_rate:
            individual['params']['fast_ma'] = random.choice([5, 9, 10, 12])
        
        if random.random() < self.mutation_rate:
            individual['params']['slow_ma'] = random.choice([13, 20, 21, 26])
        
        if random.random() < self.mutation_rate:
            individual['weight'] = random.uniform(0.5, 1.0)
        
        return individual
    
    def evolve(self, df: pd.DataFrame) -> List[Dict]:
        logger.info(f"Starting strategy evolution for {self.generations} generations...")
        
        self.population = [self.create_individual() for _ in range(self.population_size)]
        
        for gen in range(self.generations):
            fitness_scores = []
            
            for individual in self.population:
                fitness = self.evaluate_individual(individual, df)
                fitness_scores.append((individual, fitness))
            
            fitness_scores.sort(key=lambda x: x[1], reverse=True)
            
            if gen % 5 == 0:
                logger.info(f"Generation {gen}: Best fitness = {fitness_scores[0][1]:.4f}")
            
            best = [ind for ind, _ in fitness_scores[:self.population_size // 2]]
            
            new_population = best.copy()
            
            while len(new_population) < self.population_size:
                parent1, parent2 = random.sample(best, 2)
                child1, child2 = self.crossover(parent1, parent2)
                new_population.append(self.mutate(child1))
                new_population.append(self.mutate(child2))
            
            self.population = new_population[:self.population_size]
        
        best_strategies = [ind for ind, _ in fitness_scores[:10]]
        
        logger.info(f"Evolution complete. Best strategies: {len(best_strategies)}")
        
        return best_strategies


evolution_engine = StrategyEvolution()
