import requests
import pandas as pd
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from utils.logger import get_logger
import time

logger = get_logger(__name__)


class NewsFilter:
    def __init__(self):
        self.news_events = []
        self.high_impact_keywords = [
            'fed', 'interest rate', 'fomc', 'nonfarm', 'nfp',
            'gdp', 'inflation', 'cpi', 'pce', 'unemployment',
            'speech', 'press conference', 'election', 'war',
            'china', 'us-china', 'trade war', 'sanctions',
            'gold', 'xauusd', 'usd', 'dollar'
        ]
        self.calendar = {}
    
    def add_news_event(self, date: datetime, title: str, impact: str = 'medium'):
        self.news_events.append({
            'date': date,
            'title': title,
            'impact': impact,
            'active': True
        })
    
    def is_news_time(self, current_time: datetime, window_minutes: int = 60) -> bool:
        for event in self.news_events:
            if not event['active']:
                continue
            
            diff = abs((current_time - event['date']).total_seconds() / 60)
            
            if diff <= window_minutes:
                logger.warning(f"High impact news nearby: {event['title']}")
                return True
        
        return False
    
    def get_news_impact(self, current_time: datetime) -> str:
        for event in self.news_events:
            if not event['active']:
                continue
            
            diff = (current_time - event['date']).total_seconds() / 60
            
            if -30 <= diff <= 30:
                return event['impact']
        
        return 'none'
    
    def should_avoid_trading(self, current_time: datetime, confidence: float = 0.5) -> bool:
        impact = self.get_news_impact(current_time)
        
        if impact == 'high':
            return True
        
        if impact == 'medium' and confidence < 0.7:
            return True
        
        return False
    
    def load_calendar(self, filepath: str):
        try:
            df = pd.read_csv(filepath)
            for _, row in df.iterrows():
                self.add_news_event(
                    pd.to_datetime(row['date']),
                    row['title'],
                    row.get('impact', 'medium')
                )
            logger.info(f"Loaded {len(self.news_events)} news events")
        except Exception as e:
            logger.warning(f"Could not load calendar: {e}")
    
    def get_upcoming_news(self, hours: int = 4) -> List[Dict]:
        now = datetime.now()
        upcoming = []
        
        for event in self.news_events:
            diff = (event['date'] - now).total_seconds() / 3600
            
            if 0 <= diff <= hours:
                upcoming.append({
                    'time': event['date'],
                    'title': event['title'],
                    'impact': event['impact'],
                    'hours_until': diff
                })
        
        return sorted(upcoming, key=lambda x: x['hours_until'])


class EconomicCalendar:
    def __init__(self):
        self.events = []
    
    def fetch_forexfactory(self, days: int = 7) -> List[Dict]:
        try:
            url = "https://cdn.forexfactory.com/calendar.php"
            
            headers = {
                'User-Agent': 'Mozilla/5.0'
            }
            
            logger.info("Fetching economic calendar...")
            
            return []
            
        except Exception as e:
            logger.warning(f"Could not fetch calendar: {e}")
            return []
    
    def get_gold_impact_events(self) -> List[Dict]:
        gold_keywords = ['gold', 'xau', 'fed', 'usd', 'interest']
        
        return [
            event for event in self.events
            if any(kw in event.get('title', '').lower() for kw in gold_keywords)
        ]


class DynamicTrailingStop:
    def __init__(self, 
                 initial_sl_pct: float = 0.02,
                 trailing_atr_multiplier: float = 2.0,
                 trailing_activation: float = 0.01,
                 min_trailing_distance: float = 0.005):
        
        self.initial_sl_pct = initial_sl_pct
        self.trailing_atr_multiplier = trailing_atr_multiplier
        self.trailing_activation = trailing_activation
        self.min_trailing_distance = min_trailing_distance
        
        self.break_even_enabled = True
        self.break_even_pct = 0.005
    
    def calculate_initial_stop(self, entry_price: float, atr: float = None, 
                              side: str = 'buy') -> Dict:
        if side == 'buy':
            sl = entry_price * (1 - self.initial_sl_pct)
            tp = entry_price * (1 + self.initial_sl_pct * 1.5)
        else:
            sl = entry_price * (1 + self.initial_sl_pct)
            tp = entry_price * (1 - self.initial_sl_pct * 1.5)
        
        return {
            'stop_loss': sl,
            'take_profit': tp,
            'trailing_started': False,
            'best_price': entry_price,
            'current_sl': sl,
            'current_tp': tp
        }
    
    def update_trailing(self, position: Dict, current_price: float, 
                       atr: float, side: str) -> Dict:
        position = position.copy()
        
        profit_pct = (current_price - position['entry_price']) / position['entry_price']
        if side == 'sell':
            profit_pct = (position['entry_price'] - current_price) / position['entry_price']
        
        if not position.get('trailing_started') and profit_pct >= self.trailing_activation:
            position['trailing_started'] = True
            logger.info(f"Trailing activated at {profit_pct:.2%} profit")
        
        if position.get('trailing_started'):
            position['best_price'] = max(position.get('best_price', 0), current_price)
            if side == 'sell':
                position['best_price'] = min(position.get('best_price', float('inf')), current_price)
            
            trailing_distance = atr * self.trailing_atr_multiplier
            
            trailing_distance = max(trailing_distance, 
                                  current_price * self.min_trailing_distance)
            
            if side == 'buy':
                new_sl = position['best_price'] - trailing_distance
                
                if new_sl > position.get('current_sl', 0):
                    position['current_sl'] = new_sl
                    logger.debug(f"SL moved to {new_sl:.2f}")
                
                new_tp = current_price + trailing_distance * 1.5
                if new_tp > position.get('current_tp', 0):
                    position['current_tp'] = new_tp
            
            else:
                new_sl = position['best_price'] + trailing_distance
                
                if new_sl < position.get('current_sl', float('inf')):
                    position['current_sl'] = new_sl
                    logger.debug(f"SL moved to {new_sl:.2f}")
                
                new_tp = current_price - trailing_distance * 1.5
                if new_tp < position.get('current_tp', float('inf')):
                    position['current_tp'] = new_tp
        
        if self.break_even_enabled:
            profit = (current_price - position['entry_price']) / position['entry_price']
            if side == 'sell':
                profit = (position['entry_price'] - current_price) / position['entry_price']
            
            if profit >= self.break_even_pct:
                break_even_sl = position['entry_price'] * (1 + 0.001) if side == 'buy' else position['entry_price'] * (1 - 0.001)
                
                if side == 'buy' and break_even_sl > position.get('current_sl', 0):
                    position['current_sl'] = break_even_sl
                elif side == 'sell' and break_even_sl < position.get('current_sl', float('inf')):
                    position['current_sl'] = break_even_sl
        
        return position
    
    def check_stops(self, position: Dict, current_price: float, 
                   high_price: float = None, low_price: float = None,
                   side: str = 'buy') -> Optional[str]:
        if side == 'buy':
            sl = position.get('current_sl', position.get('stop_loss'))
            tp = position.get('current_tp', position.get('take_profit'))
            
            if low_price and low_price <= sl:
                return 'stop_loss'
            if high_price and high_price >= tp:
                return 'take_profit'
        
        else:
            sl = position.get('current_sl', position.get('stop_loss'))
            tp = position.get('current_tp', position.get('take_profit'))
            
            if high_price and high_price >= sl:
                return 'stop_loss'
            if low_price and low_price <= tp:
                return 'take_profit'
        
        return None


class RealSlippageTracker:
    def __init__(self):
        self.slippage_records = []
    
    def record_slippage(self, expected_price: float, actual_price: float, 
                       side: str, order_type: str = 'market'):
        slippage_pips = abs(actual_price - expected_price) / expected_price * 10000
        
        self.slippage_records.append({
            'timestamp': datetime.now(),
            'expected': expected_price,
            'actual': actual_price,
            'slippage_pips': slippage_pips,
            'side': side,
            'order_type': order_type
        })
    
    def get_average_slippage(self, n_trades: int = 100) -> float:
        if not self.slippage_records:
            return 0.2
        
        recent = self.slippage_records[-n_trades:]
        return sum(r['slippage_pips'] for r in recent) / len(recent)
    
    def get_slippage_stats(self) -> Dict:
        if not self.slippage_records:
            return {'avg': 0, 'max': 0, 'min': 0}
        
        slippages = [r['slippage_pips'] for r in self.slippage_records]
        
        return {
            'avg': sum(slippages) / len(slippages),
            'max': max(slippages),
            'min': min(slippages),
            'count': len(slippages)
        }


news_filter = NewsFilter()
dynamic_trailing = DynamicTrailingStop()
slippage_tracker = RealSlippageTracker()
