import random
import numpy as np
import pandas as pd
from typing import List, Callable
from utils.logger import get_logger

logger = get_logger(__name__)


class GeneticProgram:
    def __init__(self, population_size: int = 100, generations: int = 50,
                 mutation_rate: float = 0.1, crossover_rate: float = 0.7):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        
        self.operators = ['+', '-', '*', '/', 'abs', 'sign']
        self.terminals = ['rsi', 'macd', 'atr', 'sma', 'ema', 'close', 'volume', 'returns']
    
    def create_random_expression(self, depth: int = 3) -> str:
        if depth == 0 or random.random() < 0.3:
            return random.choice(self.terminals)
        
        op = random.choice(self.operators)
        
        if op in ['abs', 'sign']:
            return f"{op}({self.create_random_expression(depth - 1)})"
        
        left = self.create_random_expression(depth - 1)
        right = random.choice([1, 2, 5, 10, 'rsi', 'macd', 'atr'])
        
        return f"({left} {op} {right})"
    
    def evaluate_expression(self, expr: str, df: pd.DataFrame) -> pd.Series:
        try:
            available_cols = {col: df[col] for col in df.columns if col in expr}
            
            for col in available_cols:
                expr = expr.replace(col, f"df['{col}']")
            
            result = eval(expr, {'df': df, 'np': np})
            
            if isinstance(result, (int, float)):
                return pd.Series(result, index=df.index)
            
            return result
            
        except Exception as e:
            return pd.Series(0, index=df.index)
    
    def fitness(self, expr: str, df: pd.DataFrame, target_col: str = 'returns') -> float:
        try:
            signals = self.evaluate_expression(expr, df)
            
            if len(signals) < 10:
                return -999
            
            returns = df[target_col] * signals.shift(1)
            
            sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() > 0 else 0
            
            return sharpe
            
        except:
            return -999
    
    def crossover(self, expr1: str, expr2: str) -> tuple:
        if random.random() > self.crossover_rate:
            return expr1, expr2
        
        return expr1, expr2
    
    def mutate(self, expr: str) -> str:
        if random.random() < self.mutation_rate:
            return self.create_random_expression(depth=3)
        return expr
    
    def evolve(self, df: pd.DataFrame) -> List[str]:
        population = [self.create_random_expression() for _ in range(self.population_size)]
        
        for gen in range(self.generations):
            fitness_scores = [(expr, self.fitness(expr, df)) for expr in population]
            fitness_scores.sort(key=lambda x: x[1], reverse=True)
            
            if gen % 10 == 0:
                logger.info(f"Generation {gen}: Best fitness = {fitness_scores[0][1]:.4f}")
            
            best = [expr for expr, _ in fitness_scores[:self.population_size // 2]]
            
            new_population = best.copy()
            
            while len(new_population) < self.population_size:
                parent1, parent2 = random.sample(best, 2)
                child1, child2 = self.crossover(parent1, parent2)
                new_population.append(self.mutate(child1))
                new_population.append(self.mutate(child2))
            
            population = new_population[:self.population_size]
        
        best_expr = fitness_scores[0][0]
        logger.info(f"Best expression: {best_expr}")
        
        return [expr for expr, _ in fitness_scores[:10]]


gp = GeneticProgram()
