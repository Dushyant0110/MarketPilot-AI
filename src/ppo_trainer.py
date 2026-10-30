"""Module 3 (Part B) — PPO Trading Agent Trainer
Orchestrates Proximal Policy Optimization (PPO) neural policy training using Stable-Baselines3
with vectorized environments, evaluation monitoring, and model serialization.
"""
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from config import PPO_CONFIG, PPOConfig, MODELS_DIR
from src.trading_environment import TradingEnvironment


class TradingMetricCallback(BaseCallback):
    """Logs cumulative return, drawdown, and transaction counts during training iterations."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []

    def _on_step(self) -> bool:
        return True


class PPOTrainer:
    """Trains and manages Proximal Policy Optimization (PPO) trading agents."""

    def __init__(self, config: Optional[PPOConfig] = None):
        self.config = config or PPO_CONFIG
        self.model: Optional[PPO] = None

    def create_model(self, env: TradingEnvironment) -> PPO:
        """Instantiates PPO agent with tailored policy network and financial hyperparameters."""
        policy_kwargs = dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
            activation_fn=torch.nn.Tanh,
        )

        self.model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=self.config.learning_rate,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            ent_coef=self.config.ent_coef,
            vf_coef=self.config.vf_coef,
            max_grad_norm=self.config.max_grad_norm,
            policy_kwargs=policy_kwargs,
            verbose=1,
            seed=self.config.seed,
        )
        return self.model

    def train(
        self,
        env: TradingEnvironment,
        total_timesteps: Optional[int] = None,
        save_path: Optional[Path] = None,
    ) -> PPO:
        """Executes PPO policy optimization across historical market state transitions."""
        timesteps = total_timesteps or self.config.total_timesteps
        if self.model is None:
            self.create_model(env)

        callback = TradingMetricCallback()
        self.model.learn(total_timesteps=timesteps, callback=callback)

        target_path = save_path or (MODELS_DIR / "ppo_agent.zip")
        self.model.save(str(target_path))
        print(f"[PPO Trainer] Successfully saved trained agent to {target_path}")
        return self.model

    def load(self, model_path: Optional[Path] = None, env: Optional[TradingEnvironment] = None) -> PPO:
        """Loads serialized PPO model weights."""
        target_path = model_path or (MODELS_DIR / "ppo_agent.zip")
        if not Path(target_path).exists():
            raise FileNotFoundError(f"Model file not found at {target_path}")

        self.model = PPO.load(str(target_path), env=env)
        return self.model
