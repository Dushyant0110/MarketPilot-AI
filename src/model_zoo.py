"""Module 3 (Part C) — Multi-Model RL & Supervised ML Ensemble Zoo
Expands beyond PPO to boost predictive accuracy and robustness across regimes:
1. Deep Reinforcement Learning Agents:
   - PPO (Proximal Policy Optimization)
   - A2C (Advantage Actor-Critic)
   - DQN (Deep Q-Network with Experience Replay)
   - SAC (Soft Actor-Critic via Continuous-to-Discrete Action Adapter)
2. Supervised ML Alpha Predictors (Zero Data Leakage):
   - HistGradientBoostingClassifier (LightGBM-style histogram gradient boosting)
   - RandomForestClassifier (Bagged ensemble decision trees)
3. Ensemble Meta-Agent:
   - Combines predictions from all active RL + ML models using validation-calibrated
     Sharpe/Return weights and consensus voting.
"""
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import joblib
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO, A2C, DQN, SAC
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from config import (
    PPO_CONFIG,
    MULTI_MODEL_CONFIG,
    MODELS_DIR,
    PPOConfig,
    MultiModelConfig,
)
from src.trading_environment import TradingEnvironment


class ContinuousActionWrapper(gym.ActionWrapper):
    """Adapts discrete TradingEnvironment {0: HOLD, 1: BUY, 2: SELL} to continuous [-1, 1] for SAC."""

    def __init__(self, env: TradingEnvironment, buy_threshold: float = 0.25, sell_threshold: float = -0.25):
        super().__init__(env)
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def action(self, act: np.ndarray) -> int:
        val = float(np.asarray(act).flatten()[0])
        if val >= self.buy_threshold:
            return 1  # BUY
        elif val <= self.sell_threshold:
            return 2  # SELL
        return 0      # HOLD


class SACPolicyAdapter:
    """Wraps a trained SB3 SAC model so .predict(obs) outputs discrete {0, 1, 2} actions."""

    def __init__(self, sac_model: SAC, buy_threshold: float = 0.25, sell_threshold: float = -0.25):
        self.model = sac_model
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[int, Any]:
        raw_action, state = self.model.predict(obs, deterministic=deterministic)
        val = float(np.asarray(raw_action).flatten()[0])
        if val >= self.buy_threshold:
            return 1, state
        elif val <= self.sell_threshold:
            return 2, state
        return 0, state


class MLAlphaModel:
    """Supervised Machine Learning Alpha Predictor compatible with BacktestEngine (.predict(obs)).

    Trained strictly on chronological training partition (market features + regime probs)
    to predict forward return direction: 0 (HOLD), 1 (BUY), 2 (SELL).
    """

    def __init__(
        self,
        model_type: str = "hist_gbm",
        config: Optional[MultiModelConfig] = None,
    ):
        self.model_type = model_type.lower()
        self.config = config or MULTI_MODEL_CONFIG
        self.clf = self._build_classifier()

    def _build_classifier(self):
        if self.model_type == "hist_gbm":
            return HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.05,
                max_depth=5,
                l2_regularization=1.0,
                random_state=self.config.seed,
            )
        elif self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=7,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=self.config.seed,
            )
        else:
            raise ValueError(f"Unsupported ML model type: {self.model_type}")

    def fit(
        self,
        train_df: pd.DataFrame,
        train_scaled: np.ndarray,
        train_probs: np.ndarray,
        save_path: Optional[Path] = None,
    ) -> "MLAlphaModel":
        """Fits supervised classifier on (scaled_features + regime_probs) excluding future test data."""
        horizon = self.config.ml_target_horizon
        fwd_returns = train_df["Close"].pct_change(horizon).shift(-horizon).values

        # Create 3-class target: 1=BUY, 2=SELL, 0=HOLD
        labels = np.zeros(len(train_df), dtype=np.int64)
        labels[fwd_returns >= self.config.ml_buy_threshold] = 1
        labels[fwd_returns <= self.config.ml_sell_threshold] = 2

        # Drop trailing rows with NaN forward return
        valid_len = len(train_df) - horizon
        X = np.hstack([train_scaled[:valid_len], train_probs[:valid_len]])
        y = labels[:valid_len]

        self.clf.fit(X, y)

        target_path = save_path or (MODELS_DIR / f"ml_{self.model_type}.pkl")
        joblib.dump({"clf": self.clf, "model_type": self.model_type}, target_path)
        return self

    def load(self, model_path: Optional[Path] = None) -> "MLAlphaModel":
        target_path = model_path or (MODELS_DIR / f"ml_{self.model_type}.pkl")
        if not Path(target_path).exists():
            raise FileNotFoundError(f"ML Alpha model not found at {target_path}")
        payload = joblib.load(target_path)
        self.clf = payload["clf"]
        self.model_type = payload["model_type"]
        return self

    def predict_proba_obs(self, obs: np.ndarray) -> np.ndarray:
        """Returns [P(HOLD), P(BUY), P(SELL)] from a 30D TradingEnvironment observation."""
        # First 25 elements = 21 market features + 4 regime probabilities
        features_25 = np.asarray(obs, dtype=np.float32)[:25].reshape(1, -1)
        probs = self.clf.predict_proba(features_25)[0]
        # Align with classes [0, 1, 2]
        aligned = np.zeros(3, dtype=np.float32)
        for cls_idx, cls_val in enumerate(self.clf.classes_):
            if int(cls_val) in (0, 1, 2):
                aligned[int(cls_val)] = probs[cls_idx]
        return aligned

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[int, None]:
        """Confidence-gated action prediction compatible with SB3 .predict() interface."""
        probs = self.predict_proba_obs(obs)
        # Require conviction edge for directional trade to reduce turnover noise
        if probs[1] > 0.46 and probs[1] > probs[2]:
            return 1, None
        elif probs[2] > 0.46 and probs[2] > probs[1]:
            return 2, None
        return 0, None


class EnsembleTradingAgent:
    """Meta-Ensemble combining multiple DRL and Supervised ML models via weighted consensus."""

    def __init__(
        self,
        models: Dict[str, Any],
        weights: Optional[Dict[str, float]] = None,
        conviction_threshold: float = 0.25,
    ):
        self.models = models
        if weights is None:
            n = max(len(models), 1)
            self.weights = {name: 1.0 / n for name in models}
        else:
            total = sum(max(w, 0.0) for w in weights.values())
            if total <= 0:
                n = max(len(models), 1)
                self.weights = {name: 1.0 / n for name in models}
            else:
                self.weights = {k: max(v, 0.0) / total for k, v in weights.items()}
        self.conviction_threshold = conviction_threshold

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[int, Dict[str, Any]]:
        """Aggregates model votes weighted by validation performance."""
        vote_scores = np.zeros(3, dtype=np.float64)
        individual_actions = {}

        for name, model in self.models.items():
            w = self.weights.get(name, 0.0)
            if w <= 0:
                continue
            action, _ = model.predict(obs, deterministic=deterministic)
            act_int = int(action)
            individual_actions[name] = act_int
            vote_scores[act_int] += w

        # Net directional score: P(BUY) - P(SELL)
        buy_score = vote_scores[1]
        sell_score = vote_scores[2]

        if buy_score >= self.conviction_threshold and buy_score > sell_score:
            final_action = 1
        elif sell_score >= self.conviction_threshold and sell_score > buy_score:
            final_action = 2
        else:
            final_action = int(np.argmax(vote_scores))

        return final_action, {"votes": vote_scores.tolist(), "individual": individual_actions}


class MultiModelZoo:
    """Unified factory for training, saving, and loading RL + ML models."""

    SUPPORTED_MODELS = ["ppo", "a2c", "dqn", "sac", "hist_gbm", "random_forest"]

    def __init__(
        self,
        ppo_config: Optional[PPOConfig] = None,
        multi_config: Optional[MultiModelConfig] = None,
    ):
        self.ppo_config = ppo_config or PPO_CONFIG
        self.multi_config = multi_config or MULTI_MODEL_CONFIG

    def train_rl_model(
        self,
        model_name: str,
        env: TradingEnvironment,
        total_timesteps: int = 15_000,
        save_path: Optional[Path] = None,
    ):
        """Trains an SB3 RL agent (PPO, A2C, DQN, or SAC) and saves weights."""
        name = model_name.lower()
        policy_kwargs = dict(net_arch=[128, 128], activation_fn=torch.nn.Tanh)

        if name == "ppo":
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=self.ppo_config.learning_rate,
                n_steps=min(self.ppo_config.n_steps, max(len(env.df) - 1, 64)),
                batch_size=self.ppo_config.batch_size,
                n_epochs=self.ppo_config.n_epochs,
                gamma=self.ppo_config.gamma,
                gae_lambda=self.ppo_config.gae_lambda,
                clip_range=self.ppo_config.clip_range,
                ent_coef=self.ppo_config.ent_coef,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=torch.nn.Tanh),
                verbose=0,
                seed=self.ppo_config.seed,
            )
            default_file = MODELS_DIR / "ppo_agent.zip"

        elif name == "a2c":
            model = A2C(
                "MlpPolicy",
                env,
                learning_rate=self.multi_config.a2c_learning_rate,
                n_steps=self.multi_config.a2c_n_steps,
                gamma=0.99,
                ent_coef=0.01,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=torch.nn.Tanh),
                verbose=0,
                seed=self.multi_config.seed,
            )
            default_file = MODELS_DIR / "a2c_agent.zip"

        elif name == "dqn":
            model = DQN(
                "MlpPolicy",
                env,
                learning_rate=self.multi_config.dqn_learning_rate,
                buffer_size=self.multi_config.dqn_buffer_size,
                learning_starts=min(500, total_timesteps // 4),
                batch_size=64,
                gamma=0.99,
                exploration_fraction=self.multi_config.dqn_exploration_fraction,
                exploration_final_eps=0.05,
                policy_kwargs=policy_kwargs,
                verbose=0,
                seed=self.multi_config.seed,
            )
            default_file = MODELS_DIR / "dqn_agent.zip"

        elif name == "sac":
            wrapped_env = ContinuousActionWrapper(env)
            model = SAC(
                "MlpPolicy",
                wrapped_env,
                learning_rate=self.multi_config.sac_learning_rate,
                buffer_size=self.multi_config.sac_buffer_size,
                learning_starts=min(500, total_timesteps // 4),
                batch_size=64,
                gamma=0.99,
                policy_kwargs=policy_kwargs,
                verbose=0,
                seed=self.multi_config.seed,
            )
            default_file = MODELS_DIR / "sac_agent.zip"
        else:
            raise ValueError(f"Unsupported RL model '{model_name}'. Choose from ppo, a2c, dqn, sac.")

        model.learn(total_timesteps=total_timesteps)
        target_path = save_path or default_file
        model.save(str(target_path))

        if name == "sac":
            return SACPolicyAdapter(model)
        return model

    def load_model(self, model_name: str, env: Optional[TradingEnvironment] = None, models_dir: Path = MODELS_DIR):
        """Loads any trained RL or ML model from disk."""
        name = model_name.lower()
        if name == "ppo":
            return PPO.load(str(models_dir / "ppo_agent.zip"), env=env)
        elif name == "a2c":
            return A2C.load(str(models_dir / "a2c_agent.zip"), env=env)
        elif name == "dqn":
            return DQN.load(str(models_dir / "dqn_agent.zip"), env=env)
        elif name == "sac":
            wrapped_env = ContinuousActionWrapper(env) if env is not None else None
            sac_model = SAC.load(str(models_dir / "sac_agent.zip"), env=wrapped_env)
            return SACPolicyAdapter(sac_model)
        elif name in ("hist_gbm", "random_forest"):
            return MLAlphaModel(model_type=name, config=self.multi_config).load(models_dir / f"ml_{name}.pkl")
        else:
            raise ValueError(f"Unknown model name: {model_name}")

    def list_available_models(self, models_dir: Path = MODELS_DIR) -> List[str]:
        """Returns list of models currently persisted on disk."""
        mapping = {
            "ppo": models_dir / "ppo_agent.zip",
            "a2c": models_dir / "a2c_agent.zip",
            "dqn": models_dir / "dqn_agent.zip",
            "sac": models_dir / "sac_agent.zip",
            "hist_gbm": models_dir / "ml_hist_gbm.pkl",
            "random_forest": models_dir / "ml_random_forest.pkl",
        }
        return [name for name, path in mapping.items() if path.exists()]
