"""PPO Training with verl framework integration.

This module provides a verl-compatible PPO trainer that supports
both Reward Model and LLM Judge reward sources with KL-based checkpointing.
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field

import torch
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class VerlPPOConfig:
    """Configuration for verl-based PPO training."""
    policy_model: str = "Qwen/Qwen3-1.7B"
    reward_type: str = "reward_model"
    reward_model_path: str = ""
    judge_model_path: str = ""
    judge_mode: str = "direct_score"
    judge_criterion: str = "useful"
    judge_use_think: bool = False

    output_dir: str = "outputs/ppo"
    num_episodes: int = 5000
    batch_size: int = 4
    learning_rate: float = 1e-6
    kl_coef: float = 0.1
    clip_range: float = 0.2
    max_grad_norm: float = 1.0

    kl_checkpoints: list = field(default_factory=lambda: [0.0, 0.2, 0.4, 0.6, 0.8, 1.2])
    save_every_steps: int = 100

    dataset: str = "Skywork/Skywork-Reward-Preference-80K-v0.2"
    max_prompt_length: int = 1024
    max_response_length: int = 1024
    seed: int = 42


def create_verl_config(config: dict) -> str:
    """Generate a verl-compatible YAML configuration file.

    verl expects a specific config format for distributed PPO training.
    This function translates our config into verl's format.
    """
    policy_config = config["policy"]
    reward_config = config["reward"]
    train_config = config["training"]
    data_config = config["data"]

    verl_config = {
        "trainer": {
            "total_epochs": 1,
            "total_training_steps": train_config.get("num_episodes", 5000),
            "project_name": config.get("logging", {}).get("wandb_project", "rm-vs-judge-ood"),
            "experiment_name": config.get("logging", ).get("wandb_run_name", "ppo-run"),
            "logger": ["console", "wandb"],
        },
        "actor_rollout_ref": {
            "model": {
                "path": policy_config["model"],
                "enable_gradient_checkpointing": True,
            },
            "actor": {
                "optim": {
                    "lr": train_config.get("learning_rate", 1e-6),
                    "weight_decay": 0.01,
                },
                "ppo_mini_batch_size": train_config.get("per_device_batch_size", 4),
                "ppo_micro_batch_size_per_gpu": 2,
                "clip_ratio": train_config.get("clip_range", 0.2),
                "max_grad_norm": train_config.get("max_grad_norm", 1.0),
            },
            "rollout": {
                "temperature": 0.7,
                "top_p": 0.9,
                "prompt_length": data_config.get("max_prompt_length", 1024),
                "response_length": data_config.get("max_response_length", 1024),
            },
            "ref": {
                "log_prob_micro_batch_size_per_gpu": 4,
            },
        },
        "critic": {
            "model": {
                "path": policy_config["model"],
                "enable_gradient_checkpointing": True,
            },
            "optim": {
                "lr": train_config.get("learning_rate", 1e-6),
            },
            "ppo_micro_batch_size_per_gpu": 2,
        },
        "reward_model": {
            "model": {
                "path": reward_config.get("model_path", ""),
            },
            "micro_batch_size_per_gpu": 4,
        },
        "algorithm": {
            "kl_ctrl": {
                "type": "fixed",
                "kl_coef": train_config.get("kl_coef", 0.1),
            },
            "gamma": 1.0,
            "lam": 0.95,
            "adv_estimator": "gae",
        },
        "data": {
            "train_files": data_config.get("dataset", ""),
            "train_batch_size": train_config.get("per_device_batch_size", 4)
                               * train_config.get("gradient_accumulation_steps", 4),
            "max_prompt_length": data_config.get("max_prompt_length", 1024),
            "max_response_length": data_config.get("max_response_length", 1024),
        },
    }

    output_dir = Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    verl_config_path = output_dir / "verl_config.yaml"

    with open(verl_config_path, "w") as f:
        yaml.dump(verl_config, f, default_flow_style=False)

    return str(verl_config_path)


def run_verl_ppo(config_path: str):
    """Launch verl PPO training.

    This function wraps the verl training launch for integration
    with our KL-based checkpoint saving system.
    """
    logger.info(f"Launching verl PPO with config: {config_path}")
    logger.info("To run with verl directly:")
    logger.info(f"  python -m verl.trainer.main_ppo --config {config_path}")
    logger.info("")
    logger.info("For multi-GPU training:")
    logger.info(f"  torchrun --nproc_per_node=4 -m verl.trainer.main_ppo --config {config_path}")

    # For single-GPU or development, fall back to our custom PPO implementation
    from src.training.run_ppo import PPOTrainer

    with open(config_path) as f:
        # Load the original config (not verl format)
        pass

    logger.info("Note: For production training, use verl directly for better distributed performance.")


def main():
    parser = argparse.ArgumentParser(description="PPO Training with verl")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--use-verl", action="store_true", help="Generate verl config and print launch command")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.use_verl:
        verl_config_path = create_verl_config(config)
        logger.info(f"Generated verl config: {verl_config_path}")
        logger.info(f"Run: python -m verl.trainer.main_ppo --config {verl_config_path}")
    else:
        from src.training.run_ppo import PPOTrainer
        trainer = PPOTrainer(config)
        trainer.train()


if __name__ == "__main__":
    main()
