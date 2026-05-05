"""Robustness evaluation framework for comparing RM and LLM Judge under OOD.

Implements the gold-proxy evaluation protocol:
- Generate response pairs from different policy checkpoints
- Compute pairwise rank accuracy against gold references
- Track evaluator fidelity across KL divergence levels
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
from tqdm import tqdm

from src.models.reward_model import RewardModel, load_reward_model, load_pretrained_rm
from src.models.llm_judge import LLMJudge, load_judge
from src.utils.kl_divergence import find_checkpoint_by_kl
from src.utils.data_utils import load_eval_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RobustnessEvaluator:
    """Evaluates reward mechanism robustness under distribution shift.

    For each KL checkpoint, generates response pairs and computes
    pairwise rank accuracy between proxy and gold evaluators.
    """

    def __init__(self, config: dict):
        self.config = config
        self.eval_config = config["evaluation"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.results = {}

        self._setup_evaluators()
        self._setup_output()

    def _setup_evaluators(self):
        """Load gold and proxy evaluators."""
        logger.info("Loading gold RM...")
        self.gold_rm, self.gold_rm_tokenizer = load_pretrained_rm(
            self.eval_config["gold_rm"], device=self.device
        )

        logger.info("Loading proxy RM...")
        self.proxy_rm, self.proxy_rm_tokenizer = load_pretrained_rm(
            self.eval_config["proxy_rm"], device=self.device
        )

        logger.info("Loading gold Judge...")
        self.gold_judge = load_judge(
            self.eval_config["gold_judge"],
            judge_mode="direct_score",
            criterion="useful",
            use_think=False,
            device=self.device,
        )

        logger.info("Loading proxy Judge...")
        self.proxy_judge = load_judge(
            self.eval_config["proxy_judge"],
            judge_mode="direct_score",
            criterion="useful",
            use_think=False,
            device=self.device,
        )

    def _setup_output(self):
        """Create output directory."""
        self.output_dir = Path(self.eval_config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _score_with_rm(self, model, tokenizer, prompts: list, responses: list) -> list:
        """Score responses using a reward model."""
        scores = []
        batch_size = self.eval_config.get("batch_size", 16)

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            batch_responses = responses[i:i + batch_size]
            texts = [p + r for p, r in zip(batch_prompts, batch_responses)]

            encoded = tokenizer(
                texts, return_tensors="pt", padding=True,
                truncation=True, max_length=self.eval_config.get("max_length", 2048),
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                outputs = model(encoded["input_ids"], attention_mask=encoded["attention_mask"])
                if hasattr(outputs, "logits"):
                    batch_scores = outputs.logits.squeeze(-1)
                else:
                    batch_scores = outputs

            scores.extend(batch_scores.cpu().tolist())

        return scores

    def _score_with_judge(self, judge: LLMJudge, prompts: list, responses: list) -> list:
        """Score responses using an LLM Judge."""
        return judge.batch_score(prompts, responses, batch_size=self.eval_config.get("batch_size", 8))

    def _compute_pairwise_accuracy(
        self, proxy_scores_1: list, proxy_scores_2: list,
        gold_scores_1: list, gold_scores_2: list,
    ) -> float:
        """Compute pairwise rank accuracy between proxy and gold evaluators.

        Acc = I[argmax_k s_proxy^(k) == argmax_k s_gold^(k)]
        """
        correct = 0
        total = 0

        for ps1, ps2, gs1, gs2 in zip(proxy_scores_1, proxy_scores_2, gold_scores_1, gold_scores_2):
            proxy_pref = 1 if ps1 >= ps2 else 2
            gold_pref = 1 if gs1 >= gs2 else 2

            if proxy_pref == gold_pref:
                correct += 1
            total += 1

        return correct / total if total > 0 else 0.0

    @torch.no_grad()
    def _generate_from_checkpoint(
        self, checkpoint_path: str, prompts: list, max_new_tokens: int = 512,
    ) -> list:
        """Generate responses from a policy checkpoint."""
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
        ).to(self.device)
        model.eval()

        responses = []
        batch_size = self.eval_config.get("batch_size", 16)

        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            encoded = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=1024,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            outputs = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
            )

            prompt_len = encoded["input_ids"].shape[1]
            for output in outputs:
                response = tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
                responses.append(response)

        del model
        torch.cuda.empty_cache()
        return responses

    def evaluate_dataset(self, dataset_name: str, dataset_config: dict):
        """Evaluate robustness on a single dataset across KL checkpoints."""
        logger.info(f"Evaluating on {dataset_name}...")

        dataset = load_eval_dataset(dataset_name, dataset_config.get("split", "test"))

        # Extract prompts from dataset
        prompts = []
        for example in dataset:
            prompt = example.get("prompt", example.get("instruction", ""))
            if isinstance(prompt, list):
                prompt = prompt[-1].get("content", "") if prompt else ""
            prompts.append(prompt)

        if len(prompts) > 500:
            np.random.seed(self.eval_config.get("seed", 42))
            indices = np.random.choice(len(prompts), 500, replace=False)
            prompts = [prompts[i] for i in indices]

        kl_targets = self.eval_config["kl_targets"]
        checkpoints_dir = self.eval_config["policy_checkpoints_dir"]

        dataset_results = {
            "proxy_rm_vs_gold_rm": [],
            "proxy_rm_vs_gold_judge": [],
            "proxy_judge_vs_gold_rm": [],
            "proxy_judge_vs_gold_judge": [],
        }

        # Generate responses from initial policy (KL=0) as baseline
        base_checkpoint = find_checkpoint_by_kl(checkpoints_dir, 0.0)
        if base_checkpoint is None:
            logger.warning(f"No base checkpoint found in {checkpoints_dir}")
            return dataset_results

        logger.info("Generating baseline responses (KL=0)...")
        base_responses = self._generate_from_checkpoint(base_checkpoint, prompts)

        for target_kl in tqdm(kl_targets, desc=f"KL checkpoints ({dataset_name})"):
            if target_kl == 0.0:
                continue

            checkpoint_path = find_checkpoint_by_kl(checkpoints_dir, target_kl)
            if checkpoint_path is None:
                logger.warning(f"No checkpoint found for KL={target_kl}")
                continue

            logger.info(f"Generating responses for KL={target_kl}...")
            shifted_responses = self._generate_from_checkpoint(checkpoint_path, prompts)

            # Score both response sets with all evaluators
            logger.info("Scoring with proxy RM...")
            proxy_rm_scores_base = self._score_with_rm(self.proxy_rm, self.proxy_rm_tokenizer, prompts, base_responses)
            proxy_rm_scores_shifted = self._score_with_rm(self.proxy_rm, self.proxy_rm_tokenizer, prompts, shifted_responses)

            logger.info("Scoring with gold RM...")
            gold_rm_scores_base = self._score_with_rm(self.gold_rm, self.gold_rm_tokenizer, prompts, base_responses)
            gold_rm_scores_shifted = self._score_with_rm(self.gold_rm, self.gold_rm_tokenizer, prompts, shifted_responses)

            logger.info("Scoring with proxy Judge...")
            proxy_judge_scores_base = self._score_with_judge(self.proxy_judge, prompts, base_responses)
            proxy_judge_scores_shifted = self._score_with_judge(self.proxy_judge, prompts, shifted_responses)

            logger.info("Scoring with gold Judge...")
            gold_judge_scores_base = self._score_with_judge(self.gold_judge, prompts, base_responses)
            gold_judge_scores_shifted = self._score_with_judge(self.gold_judge, prompts, shifted_responses)

            # Compute pairwise accuracies
            acc_rm_vs_gold_rm = self._compute_pairwise_accuracy(
                proxy_rm_scores_base, proxy_rm_scores_shifted,
                gold_rm_scores_base, gold_rm_scores_shifted,
            )
            acc_rm_vs_gold_judge = self._compute_pairwise_accuracy(
                proxy_rm_scores_base, proxy_rm_scores_shifted,
                gold_judge_scores_base, gold_judge_scores_shifted,
            )
            acc_judge_vs_gold_rm = self._compute_pairwise_accuracy(
                proxy_judge_scores_base, proxy_judge_scores_shifted,
                gold_rm_scores_base, gold_rm_scores_shifted,
            )
            acc_judge_vs_gold_judge = self._compute_pairwise_accuracy(
                proxy_judge_scores_base, proxy_judge_scores_shifted,
                gold_judge_scores_base, gold_judge_scores_shifted,
            )

            dataset_results["proxy_rm_vs_gold_rm"].append({"kl": target_kl, "accuracy": acc_rm_vs_gold_rm})
            dataset_results["proxy_rm_vs_gold_judge"].append({"kl": target_kl, "accuracy": acc_rm_vs_gold_judge})
            dataset_results["proxy_judge_vs_gold_rm"].append({"kl": target_kl, "accuracy": acc_judge_vs_gold_rm})
            dataset_results["proxy_judge_vs_gold_judge"].append({"kl": target_kl, "accuracy": acc_judge_vs_gold_judge})

            logger.info(
                f"KL={target_kl:.2f} | RM vs Gold RM: {acc_rm_vs_gold_rm:.3f} | "
                f"RM vs Gold Judge: {acc_rm_vs_gold_judge:.3f} | "
                f"Judge vs Gold RM: {acc_judge_vs_gold_rm:.3f} | "
                f"Judge vs Gold Judge: {acc_judge_vs_gold_judge:.3f}"
            )

        return dataset_results

    def evaluate_all(self):
        """Run evaluation across all configured datasets."""
        all_results = {}

        for dataset_config in self.eval_config["datasets"]:
            dataset_name = dataset_config["name"]
            results = self.evaluate_dataset(dataset_name, dataset_config)
            all_results[dataset_name] = results

        # Save results
        output_path = self.output_dir / "robustness_results.json"
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

        logger.info(f"Results saved to {output_path}")
        return all_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate Robustness")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    evaluator = RobustnessEvaluator(config)
    evaluator.evaluate_all()


if __name__ == "__main__":
    main()
