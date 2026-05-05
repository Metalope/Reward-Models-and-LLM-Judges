"""PPO Training pipeline with KL divergence tracking and checkpoint saving.

Supports both Reward Model and LLM Judge as reward sources.
Designed to work with the verl framework for distributed training.
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
import yaml
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from accelerate import Accelerator
from tqdm import tqdm

from src.models.reward_model import load_reward_model, load_pretrained_rm
from src.models.llm_judge import LLMJudge
from src.utils.kl_divergence import compute_kl_divergence, estimate_kl_divergence_batch
from src.utils.data_utils import load_skywork_preference, prepare_ppo_prompts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PPOTrainer:
    """PPO Trainer with KL-based checkpoint saving.

    Implements the standard RLHF objective:
    J(theta) = E[R(x,y) - beta * KL(pi_theta || pi_ref)]
    """

    def __init__(self, config: dict):
        self.config = config
        self.policy_config = config["policy"]
        self.reward_config = config["reward"]
        self.train_config = config["training"]
        self.data_config = config["data"]

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.kl_checkpoints = self.train_config.get("kl_checkpoints", [0.0, 0.2, 0.4, 0.6, 0.8, 1.2])
        self.saved_kl_checkpoints = set()

        self._setup_models()
        self._setup_data()
        self._setup_output()

    def _setup_models(self):
        """Initialize policy, reference, and reward models."""
        logger.info(f"Loading policy model: {self.policy_config['model']}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.policy_config["model"], trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.policy_model = AutoModelForCausalLM.from_pretrained(
            self.policy_config["model"],
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2" if self.policy_config.get("use_flash_attention", True) else "eager",
            trust_remote_code=True,
        ).to(self.device)

        self.reference_model = AutoModelForCausalLM.from_pretrained(
            self.policy_config["model"],
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2" if self.policy_config.get("use_flash_attention", True) else "eager",
            trust_remote_code=True,
        ).to(self.device)
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False

        # Setup reward source
        if self.reward_config["type"] == "reward_model":
            logger.info(f"Loading reward model: {self.reward_config['model_path']}")
            self.reward_model, self.reward_tokenizer = load_reward_model(
                self.reward_config["model_path"], device=self.device
            )
            self.reward_fn = self._compute_rm_reward
        elif self.reward_config["type"] == "llm_judge":
            logger.info(f"Loading LLM Judge: {self.reward_config['model_path']}")
            self.judge = LLMJudge(
                model_name=self.reward_config["model_path"],
                judge_mode=self.reward_config.get("judge_mode", "direct_score"),
                criterion=self.reward_config.get("criterion", "useful"),
                use_think=self.reward_config.get("use_think", False),
                max_new_tokens=self.reward_config.get("max_judge_length", 512),
                device=self.device,
            )
            self.reward_fn = self._compute_judge_reward
        else:
            raise ValueError(f"Unknown reward type: {self.reward_config['type']}")

    def _setup_data(self):
        """Load and prepare training data."""
        dataset = load_skywork_preference(
            split="train",
            max_samples=self.data_config.get("max_samples"),
            seed=self.data_config.get("seed", 42),
        )
        self.prompts = prepare_ppo_prompts(
            dataset, self.tokenizer,
            max_prompt_length=self.data_config.get("max_prompt_length", 1024),
        )
        logger.info(f"Loaded {len(self.prompts)} prompts for PPO training")

    def _setup_output(self):
        """Create output directories."""
        self.output_dir = Path(self.train_config["output_dir"])
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _compute_rm_reward(self, prompts: list, responses: list) -> torch.Tensor:
        """Compute rewards using the reward model."""
        texts = [p + r for p, r in zip(prompts, responses)]
        encoded = self.reward_tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=self.policy_config.get("max_length", 2048),
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            rewards = self.reward_model(encoded["input_ids"], encoded["attention_mask"])
        return rewards

    def _compute_judge_reward(self, prompts: list, responses: list) -> torch.Tensor:
        """Compute rewards using the LLM Judge."""
        # Strip chat template formatting to get raw prompts for judge
        raw_prompts = []
        for p in prompts:
            # Simple heuristic to extract user content
            if "<|im_start|>user" in p:
                content = p.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0]
            elif "[INST]" in p:
                content = p.split("[INST]")[-1].split("[/INST]")[0]
            else:
                content = p
            raw_prompts.append(content.strip())

        scores = self.judge.batch_score(raw_prompts, responses, batch_size=self.reward_config.get("batch_size", 8))
        return torch.tensor(scores, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _generate_responses(self, prompt_batch: list) -> list:
        """Generate responses from the current policy."""
        encoded = self.tokenizer(
            prompt_batch, return_tensors="pt", padding=True,
            truncation=True, max_length=self.data_config.get("max_prompt_length", 1024),
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        outputs = self.policy_model.generate(
            **encoded,
            max_new_tokens=self.data_config.get("max_response_length", 1024),
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        responses = []
        prompt_len = encoded["input_ids"].shape[1]
        for output in outputs:
            response = self.tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
            responses.append(response)

        return responses

    def _compute_advantages(self, rewards: torch.Tensor, kl_penalties: torch.Tensor) -> torch.Tensor:
        """Compute advantages: R(x,y) - beta * KL."""
        beta = self.train_config.get("kl_coef", 0.1)
        advantages = rewards - beta * kl_penalties
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages

    def _ppo_step(self, prompt_batch: list, response_batch: list, advantages: torch.Tensor):
        """Perform a single PPO update step."""
        texts = [p + r for p, r in zip(prompt_batch, response_batch)]
        encoded = self.tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=self.policy_config.get("max_length", 2048),
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        # Compute current policy log probs
        outputs = self.policy_model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
        logits = outputs.logits[:, :-1, :]
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, encoded["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)

        # Compute old policy log probs
        with torch.no_grad():
            old_outputs = self.reference_model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"])
            old_logits = old_outputs.logits[:, :-1, :]
            old_log_probs = torch.nn.functional.log_softmax(old_logits, dim=-1)
            old_token_log_probs = old_log_probs.gather(-1, encoded["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)

        # PPO clipped objective
        mask = encoded["attention_mask"][:, 1:].float()
        ratio = torch.exp((token_log_probs - old_token_log_probs) * mask)
        ratio_mean = (ratio * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)

        clip_range = self.train_config.get("clip_range", 0.2)
        clipped_ratio = torch.clamp(ratio_mean, 1 - clip_range, 1 + clip_range)

        policy_loss = -torch.min(ratio_mean * advantages, clipped_ratio * advantages).mean()

        return policy_loss

    def _estimate_current_kl(self, sample_size: int = 50) -> float:
        """Estimate current KL divergence between policy and reference."""
        indices = np.random.choice(len(self.prompts), min(sample_size, len(self.prompts)), replace=False)
        sample_prompts = [self.prompts[i] for i in indices]
        sample_responses = self._generate_responses(sample_prompts)

        kl = estimate_kl_divergence_batch(
            self.policy_model, self.reference_model, self.tokenizer,
            sample_prompts, sample_responses,
            batch_size=8, device=self.device,
        )
        return kl

    def _save_checkpoint(self, step: int, kl_value: float):
        """Save a policy checkpoint with metadata."""
        ckpt_name = f"checkpoint_kl{kl_value:.2f}_step{step}"
        ckpt_path = self.checkpoint_dir / ckpt_name
        ckpt_path.mkdir(parents=True, exist_ok=True)

        self.policy_model.save_pretrained(ckpt_path)
        self.tokenizer.save_pretrained(ckpt_path)

        metadata = {
            "step": step,
            "kl_divergence": kl_value,
            "reward_type": self.reward_config["type"],
        }
        with open(ckpt_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved checkpoint at KL={kl_value:.3f}, step={step}")

    def _check_kl_checkpoint(self, step: int, current_kl: float):
        """Check if we should save a checkpoint at the current KL value."""
        for target_kl in self.kl_checkpoints:
            if target_kl in self.saved_kl_checkpoints:
                continue
            if abs(current_kl - target_kl) < 0.05 or (current_kl > target_kl and target_kl not in self.saved_kl_checkpoints):
                self._save_checkpoint(step, target_kl)
                self.saved_kl_checkpoints.add(target_kl)

    def train(self):
        """Run the PPO training loop."""
        optimizer = torch.optim.AdamW(
            self.policy_model.parameters(),
            lr=self.train_config.get("learning_rate", 1e-6),
        )

        batch_size = self.train_config.get("per_device_batch_size", 4)
        num_episodes = self.train_config.get("num_episodes", 5000)
        log_every = self.config.get("logging", {}).get("log_every_steps", 10)
        save_every = self.train_config.get("save_every_steps", 100)

        # Save initial checkpoint (KL=0)
        self._save_checkpoint(0, 0.0)
        self.saved_kl_checkpoints.add(0.0)

        logger.info(f"Starting PPO training for {num_episodes} episodes")
        logger.info(f"Reward type: {self.reward_config['type']}")
        logger.info(f"KL checkpoints: {self.kl_checkpoints}")

        training_log = []

        for step in tqdm(range(1, num_episodes + 1), desc="PPO Training"):
            # Sample a batch of prompts
            indices = np.random.choice(len(self.prompts), batch_size, replace=False)
            prompt_batch = [self.prompts[i] for i in indices]

            # Generate responses
            response_batch = self._generate_responses(prompt_batch)

            # Compute rewards
            rewards = self.reward_fn(prompt_batch, response_batch)

            # Compute KL penalties
            texts = [p + r for p, r in zip(prompt_batch, response_batch)]
            encoded = self.tokenizer(
                texts, return_tensors="pt", padding=True,
                truncation=True, max_length=self.policy_config.get("max_length", 2048),
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            kl_penalties = compute_kl_divergence(
                self.policy_model, self.reference_model,
                encoded["input_ids"], encoded["attention_mask"],
            )

            # Compute advantages and perform PPO step
            advantages = self._compute_advantages(rewards, kl_penalties)
            loss = self._ppo_step(prompt_batch, response_batch, advantages)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy_model.parameters(),
                self.train_config.get("max_grad_norm", 1.0),
            )
            optimizer.step()

            # Logging
            if step % log_every == 0:
                avg_reward = rewards.mean().item()
                avg_kl = kl_penalties.mean().item()
                log_entry = {
                    "step": step,
                    "loss": loss.item(),
                    "avg_reward": avg_reward,
                    "avg_kl": avg_kl,
                }
                training_log.append(log_entry)
                logger.info(
                    f"Step {step}: loss={loss.item():.4f}, "
                    f"reward={avg_reward:.4f}, kl={avg_kl:.4f}"
                )

            # Check KL checkpoints periodically
            if step % save_every == 0:
                current_kl = self._estimate_current_kl()
                self._check_kl_checkpoint(step, current_kl)

                # Early stopping if KL exceeds max target
                if current_kl > max(self.kl_checkpoints) * 1.5:
                    logger.info(f"KL divergence ({current_kl:.3f}) exceeded threshold. Stopping.")
                    break

        # Save final training log
        with open(self.output_dir / "training_log.json", "w") as f:
            json.dump(training_log, f, indent=2)

        logger.info("PPO training complete.")


def main():
    parser = argparse.ArgumentParser(description="Run PPO Training")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    trainer = PPOTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
