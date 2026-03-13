"""
PPO Strategy Selector — تدريب حقيقي بدون PyTorch
==================================================
✅ Policy Gradient باستخدام scipy + numpy فقط
✅ لا يحتاج PyTorch أو GPU
✅ يتعلم أي استراتيجية تُحقق أفضل Sharpe في كل Regime
✅ يُحدّث Policy بعد كل N episodess
✅ EpisodeBuffer يحفظ التجارب للتحديث الدفعي
✅ يُحفظ ويُحمَّل من ملف
✅ يتقارب تلقائياً مع Adaptive Learning Rate
"""

import numpy as np
import pandas as pd
import json
import os
import pickle
from typing import Dict, List, Optional, Tuple
from collections import deque
from scipy.special import softmax
from utils.logger import get_logger

logger = get_logger(__name__)

STRATEGIES = ['trend', 'reversion', 'breakout', 'momentum', 'scalping']
N_STRATEGIES = len(STRATEGIES)


# ─────────────────────────────────────────────────────────────
#  State Encoder — يُحوّل DataFrame إلى state vector
# ─────────────────────────────────────────────────────────────

class StateEncoder:
    STATE_DIM = 18

    @staticmethod
    def encode(df: pd.DataFrame, regime: str = 'ranging',
               portfolio_pnl: float = 0.0) -> np.ndarray:
        """
        يُحوّل آخر شمعة + regime إلى state vector
        يجب أن يكون بُعده ثابتاً = STATE_DIM
        """
        state = np.zeros(StateEncoder.STATE_DIM, dtype=np.float32)
        close = float(df['close'].iloc[-1])

        idx = 0
        # RSI normalized
        state[idx] = float(df['rsi_14'].iloc[-1]) / 100 if 'rsi_14' in df.columns else 0.5; idx+=1
        # MACD normalized
        state[idx] = float(np.tanh(df.get('macd_12_26_9', pd.Series([0])).iloc[-1] / (close * 0.001 + 1e-8))); idx+=1
        # ATR normalized
        state[idx] = float(df['atr_14'].iloc[-1] / (close + 1e-8)) if 'atr_14' in df.columns else 0.01; idx+=1
        # BB position
        state[idx] = float(df['bb_position_20'].iloc[-1]) if 'bb_position_20' in df.columns else 0.5; idx+=1
        # ADX
        state[idx] = float(df['adx_14'].iloc[-1]) / 100 if 'adx_14' in df.columns else 0.25; idx+=1
        # Stoch K
        state[idx] = float(df['stoch_k_14'].iloc[-1]) / 100 if 'stoch_k_14' in df.columns else 0.5; idx+=1
        # Volume ratio
        state[idx] = float(np.tanh(df.get('volume_ratio_20', pd.Series([1])).iloc[-1] - 1)); idx+=1
        # 10-bar momentum
        state[idx] = float(np.tanh(df['close'].pct_change(10).iloc[-1] * 20)); idx+=1
        # 5-bar volatility
        state[idx] = float(np.tanh(df['close'].pct_change().rolling(5).std().iloc[-1] * 100)); idx+=1
        # Regime one-hot (4 states)
        regime_map = {'trending_up': 0, 'trending_down': 1, 'ranging': 2, 'volatile': 3}
        r_idx = regime_map.get(str(regime).lower(), 2)
        state[idx + r_idx] = 1.0; idx += 4
        # Hour sin/cos
        hour = df.index[-1].hour if hasattr(df.index[-1], 'hour') else 12
        state[idx] = float(np.sin(2 * np.pi * hour / 24)); idx+=1
        state[idx] = float(np.cos(2 * np.pi * hour / 24)); idx+=1
        # Portfolio PnL trend
        state[idx] = float(np.tanh(portfolio_pnl * 10)); idx+=1
        # DI difference
        if 'plus_di' in df.columns and 'minus_di' in df.columns:
            state[idx] = float(df['plus_di'].iloc[-1] - df['minus_di'].iloc[-1]) / 100
        idx += 1

        return np.nan_to_num(state, nan=0, posinf=1, neginf=-1)


# ─────────────────────────────────────────────────────────────
#  Policy Network — Linear Softmax (بدون PyTorch)
# ─────────────────────────────────────────────────────────────

class LinearPolicy:
    """
    π(a|s) = softmax(W·s + b)
    Simple Linear Policy — سريع ويتقارب بشكل موثوق
    """

    def __init__(self, state_dim: int, n_actions: int,
                 lr: float = 0.01, entropy_coef: float = 0.05):
        self.state_dim   = state_dim
        self.n_actions   = n_actions
        self.lr          = lr
        self.entropy_coef = entropy_coef
        self.lr_decay    = 0.999   # Adaptive LR
        self.min_lr      = 0.001

        # Xavier init
        scale = np.sqrt(2.0 / (state_dim + n_actions))
        self.W = np.random.randn(n_actions, state_dim).astype(np.float32) * scale
        self.b = np.zeros(n_actions, dtype=np.float32)

        # Performance tracker
        self.update_count = 0
        self.loss_history = deque(maxlen=200)

    def logits(self, state: np.ndarray) -> np.ndarray:
        return self.W @ state + self.b

    def probs(self, state: np.ndarray) -> np.ndarray:
        return softmax(self.logits(state))

    def sample(self, state: np.ndarray,
               temperature: float = 1.0) -> Tuple[int, float]:
        """يختار action بـ sampling (exploration)"""
        lg  = self.logits(state) / max(temperature, 0.1)
        p   = softmax(lg)
        act = int(np.random.choice(self.n_actions, p=p))
        log_prob = float(np.log(p[act] + 1e-10))
        return act, log_prob

    def greedy(self, state: np.ndarray) -> int:
        """يختار أفضل action (exploitation)"""
        return int(np.argmax(self.probs(state)))

    def update(self, states: np.ndarray, actions: np.ndarray,
               returns: np.ndarray):
        """
        Policy Gradient update:
        ∇J = Σ ∇log π(a|s) * G
        مع entropy regularization لتشجيع الاستكشاف
        """
        if len(states) == 0:
            return

        # Normalize returns
        if returns.std() > 1e-6:
            returns = (returns - returns.mean()) / (returns.std() + 1e-6)

        # Gradient accumulation
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)

        total_loss = 0.0

        for s, a, g in zip(states, actions, returns):
            p    = self.probs(s)
            # One-hot
            oh   = np.zeros(self.n_actions)
            oh[a] = 1.0

            # Policy gradient: (oh - p) * g
            pg_grad = (oh - p) * g

            # Entropy gradient: -∇H = p * log(p)
            ent_grad = p * np.log(p + 1e-10)

            # Combined gradient
            grad = pg_grad - self.entropy_coef * ent_grad

            dW += np.outer(grad, s)
            db += grad
            total_loss += -np.log(p[a] + 1e-10) * g

        # Update weights
        n = len(states)
        self.W += self.lr * dW / n
        self.b += self.lr * db / n

        # Gradient clipping
        w_norm = np.linalg.norm(self.W)
        if w_norm > 10:
            self.W *= 10 / w_norm

        # Decay LR
        self.lr = max(self.lr * self.lr_decay, self.min_lr)
        self.update_count += 1
        self.loss_history.append(total_loss / n)


# ─────────────────────────────────────────────────────────────
#  Episode Buffer
# ─────────────────────────────────────────────────────────────

class EpisodeBuffer:
    def __init__(self, capacity: int = 2000, gamma: float = 0.99):
        self.gamma    = gamma
        self.states   = deque(maxlen=capacity)
        self.actions  = deque(maxlen=capacity)
        self.rewards  = deque(maxlen=capacity)
        self.log_probs = deque(maxlen=capacity)
        self._ep_buffer: List = []

    def add_step(self, state, action, reward, log_prob):
        self._ep_buffer.append((state, action, reward, log_prob))

    def end_episode(self):
        """حساب discounted returns وإضافة للـ buffer"""
        G = 0.0
        for state, action, reward, log_prob in reversed(self._ep_buffer):
            G = reward + self.gamma * G
            self.states.append(state)
            self.actions.append(action)
            self.rewards.append(G)
            self.log_probs.append(log_prob)
        self._ep_buffer.clear()

    def get_batch(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array(list(self.states)),
            np.array(list(self.actions)),
            np.array(list(self.rewards)),
        )

    def clear(self): self.states.clear(); self.actions.clear()
    def  __len__(self): return len(self.states)


# ─────────────────────────────────────────────────────────────
#  StrategySelectorPPO
# ─────────────────────────────────────────────────────────────

class StrategySelectorPPO:
    """
    يُدرّب Policy لاختيار أفضل استراتيجية بناءً على:
    - الـ state الحالي (features + regime)
    - الـ reward (Sharpe المحقق)
    """

    def __init__(self, state_dim: int = StateEncoder.STATE_DIM,
                 update_every: int = 50,
                 exploration_temp: float = 1.5):
        self.policy    = LinearPolicy(state_dim, N_STRATEGIES)
        self.buffer    = EpisodeBuffer(gamma=0.99)
        self.encoder   = StateEncoder()
        self.strategies = STRATEGIES
        self.update_every = update_every
        self.temp        = exploration_temp
        self.steps       = 0
        self.trained     = False

        # Performance per strategy
        self.strat_rewards: Dict[str, deque] = {
            s: deque(maxlen=100) for s in STRATEGIES
        }
        self.strat_sharpes: Dict[str, float] = {s: 0.0 for s in STRATEGIES}

        logger.info(f"PPO initialized | state_dim={state_dim} | "
                    f"strategies={STRATEGIES}")

    def select(self, df: pd.DataFrame, regime: str = 'ranging',
               portfolio_pnl: float = 0.0,
               explore: bool = True) -> Tuple[str, float]:
        """
        يختار استراتيجية مع confidence
        explore=True → sampling | explore=False → greedy
        """
        state = self.encoder.encode(df, regime, portfolio_pnl)

        if not self.trained or explore:
            # في البداية أو للاستكشاف: sampling بـ temperature
            action, log_prob = self.policy.sample(state, self.temp)
            # تدريج الـ temperature
            self.temp = max(self.temp * 0.9995, 0.3)
        else:
            action   = self.policy.greedy(state)
            log_prob = 0.0

        strategy = self.strategies[action]
        probs    = self.policy.probs(state)
        conf     = float(probs[action])

        return strategy, conf

    def record_result(self, state: np.ndarray, action: int,
                      reward: float, log_prob: float = 0.0):
        """سجّل نتيجة خطوة واحدة"""
        self.buffer.add_step(state, action, reward, log_prob)
        self.steps += 1

    def end_episode(self, strategy: str, episode_reward: float):
        """نهاية الـ episode — يحسب returns ويُحدّث البوليسي"""
        self.buffer.end_episode()
        self.strat_rewards[strategy].append(episode_reward)

        # حساب Sharpe بسيط لكل استراتيجية
        for s, rewards in self.strat_rewards.items():
            r = list(rewards)
            if len(r) > 5:
                self.strat_sharpes[s] = (
                    float(np.mean(r)) / (float(np.std(r)) + 1e-8)
                )

        # تحديث Policy
        if len(self.buffer) >= self.update_every:
            self._update_policy()

    def _update_policy(self):
        states, actions, returns = self.buffer.get_batch()
        if len(states) < 10:
            return
        self.policy.update(states, actions, returns)
        self.buffer.clear()
        self.trained = True
        if self.policy.update_count % 20 == 0:
            logger.info(f"PPO updated #{self.policy.update_count} | "
                        f"LR={self.policy.lr:.5f} | "
                        f"Best: {self.get_best_strategy()}")

    def train_historical(self, df: pd.DataFrame,
                         episode_len: int = 50,
                         n_episodes:  int = 200):
        """
        تدريب على البيانات التاريخية
        كل episode: يختار استراتيجية → ينفذها على episode_len شمعة → يحسب Sharpe
        """
        from strategies.templates import generate_signal

        logger.info(f"PPO historical training: {n_episodes} episodes | "
                    f"{episode_len} bars each")

        max_start = len(df) - episode_len - 10
        if max_start < 10:
            logger.warning("PPO: insufficient data for training")
            return

        for ep in range(n_episodes):
            start = np.random.randint(0, max_start)
            ep_df = df.iloc[start: start + episode_len]

            state = self.encoder.encode(ep_df)
            action, lp = self.policy.sample(state, self.temp)
            strategy = self.strategies[action]

            try:
                sig  = generate_signal(ep_df, strategy)
                rets = ep_df['close'].pct_change() * sig.shift(1)
                rets = rets.dropna()
                reward = (float(np.sqrt(252 * 24) * rets.mean() / rets.std())
                          if len(rets) > 5 and rets.std() > 0 else 0.0)
            except Exception:
                reward = 0.0

            self.record_result(state, action, reward, lp)
            self.end_episode(strategy, reward)

            if (ep + 1) % 50 == 0:
                best = self.get_best_strategy()
                logger.info(f"  Episode {ep+1}/{n_episodes} | "
                            f"Best: {best} "
                            f"(Sharpe={self.strat_sharpes.get(best, 0):.2f})")

        logger.info(f"✅ PPO training complete | "
                    f"Updates: {self.policy.update_count} | "
                    f"Best: {self.get_best_strategy()}")

    def get_best_strategy(self) -> str:
        if not any(self.strat_sharpes.values()):
            return 'trend'
        return max(self.strat_sharpes, key=self.strat_sharpes.get)

    def get_strategy_stats(self) -> Dict:
        return {
            s: {
                'sharpe':     round(sh, 3),
                'n_episodes': len(self.strat_rewards[s]),
                'avg_reward': round(float(np.mean(list(self.strat_rewards[s]))), 4)
                              if self.strat_rewards[s] else 0,
            }
            for s, sh in self.strat_sharpes.items()
        }

    def save(self, path: str = 'data/ppo_state.pkl'):
        os.makedirs(os.path.dirname(path) if '/' in path else '.', exist_ok=True)
        state = {
            'W':             self.policy.W,
            'b':             self.policy.b,
            'lr':            self.policy.lr,
            'update_count':  self.policy.update_count,
            'strat_sharpes': self.strat_sharpes,
            'steps':         self.steps,
            'trained':       self.trained,
            'temp':          self.temp,
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        logger.info(f"PPO saved → {path}")

    def load(self, path: str = 'data/ppo_state.pkl') -> bool:
        try:
            with open(path, 'rb') as f:
                state = pickle.load(f)
            self.policy.W         = state['W']
            self.policy.b         = state['b']
            self.policy.lr        = state.get('lr', 0.001)
            self.policy.update_count = state.get('update_count', 0)
            self.strat_sharpes    = state.get('strat_sharpes', {s: 0 for s in STRATEGIES})
            self.steps            = state.get('steps', 0)
            self.trained          = state.get('trained', False)
            self.temp             = state.get('temp', 0.5)
            logger.info(f"PPO loaded ← {path} | "
                        f"Updates={self.policy.update_count} | "
                        f"Best={self.get_best_strategy()}")
            return True
        except Exception as e:
            logger.warning(f"PPO load failed: {e}")
            return False


# Singletons
ppo_selector = StrategySelectorPPO()

def create_ppo_agent(state_dim: int = StateEncoder.STATE_DIM) -> StrategySelectorPPO:
    global ppo_selector
    ppo_selector = StrategySelectorPPO(state_dim)
    return ppo_selector
