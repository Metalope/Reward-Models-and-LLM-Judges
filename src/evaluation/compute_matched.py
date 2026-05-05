"""Compute-matched evaluation: compare RM and LLM Judge under matched compute budgets.

The LLM Judge prompt is compressed (no chain-of-thought) to match RM inference cost.
Evaluates with both 1.7B and 4B policy models.
"""

import os
import json
import argparse
import logging
from pathlib import Path

import torch
import yaml
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

from src.models.reward_model import load_pretrained_rm
from src.models.llm_judge import load_judge
from src.utils.kl_divergence import find_checkpoint_by_kl
from src.utils.data_utils import load_eval_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ComputeMatchedEvaluator:
    """Evaluates RM vs Judge under matched compute budgets.

    Key difference from standard evaluation:
    - Judge uses compressed prompt (no Think phase) to reduce inference cost
    - Tests both 1.7B and 4B policy models
    """

    def __init__(self, config: dict):
        self.config = config
        self.eval_config = config["evaluation"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self._setup_evaluators()
        self._setup_output()

    def _setup_evaluators(self):
        logger.info("Loading evaluators for compute-matched comparison...")

        self.gold_rm, self.gold_rm_tokenizer = load_pretrained_rm(
            self.eval_config["gold_rm"], device=self.device
        )
        self.proxy_rm, self.proxy_rm_tokenizer = load_pretrained_rm(
            self.eval_config["proxy_rm"], device=self.device
        )
        self.gold_judge = load_judge(
            self.eval_config["gold_judge"],
            judge_mode="direct_score", criterion="useful",
            use_think=False, device=self.device,
        )
        # Compute-matched: no Think phase for proxy judge
        self.proxy_judge = load_judge(
            self.eval_config["proxy_judge"],
            judge_mode="direct_score", criterion="useful",
            use_think=False, device=self.device,
        )

    def _setup_output(self):
        self.output_dir = Path(self.eval_config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _score_with_rm(self, model, tokenizer, prompts, responses):
        scores = []
        batch_size = self.eval_config.get("batch_size", 16)
        for i in range(0, len(prompts), batch_size):
            texts = [p + r for p, r in zip(prompts[i:i+batch_size], responses[i:i+batch_size])]
            encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                outputs = model(encoded["input_ids"], attention_mask=encoded["attention_mask"])
                if hasattr(outputs, "logits"):
                    batch_scores = outputs.logits.squeeze(-1)
                else:
                    batch_scores = outputs
            scores.extend(batch_scores.cpu().tolist())
        return scores

    def _compute_pairwise_accuracy(self, proxy_1, proxy_2, gold_1, gold_2):
        correct = sum(1 for p1, p2, g1, g2 in zip(proxy_1, proxy_2, gold_1, gold_2)
                      if (1 if p1 >= p2 else 2) == (1 if g1 >= g2 else 2))
        return correct / len(proxy_1) if proxy_1 else 0.0

    @torch.no_grad()
    def _generate_from_checkpoint(self, checkpoint_path, prompts):
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path, torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", trust_remote_code=True,
        ).to(self.device)
        model.eval()

        responses = []
        batch_size = self.eval_config.get("batch_size", 16)
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i+batch_size]
            encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            outputs = model.generate(
                **encoded, max_new_tokens=512, do_sample=True,
                temperature=0.7, top_p=0.9, pad_token_id=tokenizer.pad_token_id,
            )
            prompt_len = encoded["input_ids"].shape[1]
            for output in outputs:
                responses.append(tokenizer.decode(output[prompt_len:], skip_special_tokens=True))

        del model
        torch.cuda.empty_cache()
        return responses

    def evaluate_policy_scale(self, policy_size: str, checkpoints_dir: str):
        """Evaluate for a specific policy model size."""
        all_results = {}
        kl_targets = self.eval_config["kl_targets"]

        for dataset_config in self.eval_config["datasets"]:
            dataset_name = dataset_config["name"]
            logger.info(f"Compute-matched eval on {dataset_name} (policy={policy_size})...")

            dataset = load_eval_dataset(dataset_name, dataset_config.get("split", "test"))
            prompts = [
                ex.get("prompt", ex.get("instruction", ""))
                for ex in dataset
            ]
            prompts = [p[-1].get("content", "") if isinstance(p, list) else p for p in prompts]

            if len(prompts) > 500:
                np.random.seed(42)
                indices = np.random.choice(len(prompts), 500, replace=False)
                prompts = [prompts[i] for i in indices]

            dataset_results = {
                "proxy_rm_vs_gold_rm": [],
                "proxy_rm_vs_gold_judge": [],
                "proxy_judge_vs_gold_rm": [],
                "proxy_judge_vs_gold_judge": [],
            }

            base_checkpoint = find_checkpoint_by_kl(checkpoints_dir, 0.0)
            if not base_checkpoint:
                continue

            base_responses = self._generate_from_checkpoint(base_checkpoint, prompts)

            for target_kl in tqdm(kl_targets, desc=f"KL ({dataset_name}, {policy_size})"):
                if target_kl == 0.0:
                    continue

                ckpt = find_checkpoint_by_kl(checkpoints_dir, target_kl)
                if not ckpt:
                    continue

                shifted_responses = self._generate_from_checkpoint(ckpt, prompts)

                # Score all combinations
                prm_base = self._score_with_rm(self.proxy_rm, self.proxy_rm_tokenizer, prompts, base_responses)
                prm_shift = self._score_with_rm(self.proxy_rm, self.proxy_rm_tokenizer, prompts, shifted_responses)
                grm_base = self._score_with_rm(self.gold_rm, self.gold_rm_tokenizer, prompts, base_responses)
                grm_shift = self._score_with_rm(self.gold_rm, self.gold_rm_tokenizer, prompts, shifted_responses)
                pj_base = self.proxy_judge.batch_score(prompts, base_responses)
                pj_shift = self.proxy_judge.batch_score(prompts, shifted_responses)
                gj_base = self.gold_judge.batch_score(prompts, base_responses)
                gj_shift = self.gold_judge.batch_score(prompts, shifted_responses)

                dataset_results["proxy_rm_vs_gold_rm"].append({
                    "kl": target_kl,
                    "accuracy": self._compute_pairwise_accuracy(prm_base, prm_shift, grm_base, grm_shift),
                })
                dataset_results["proxy_rm_vs_gold_judge"].append({
                    "kl": target_kl,
                    "accuracy": self._compute_pairwise_accuracy(prm_base, prm_shift, gj_base, gj_shift),
                })
                dataset_results["proxy_judge_vs_gold_rm"].append({
                    "kl": target_kl,
                    "accuracy": self._compute_pairwise_accuracy(pj_base, pj_shift, grm_base, grm_shift),
                })
                dataset_results["proxy_judge_vs_gold_judge"].append({
                    "kl": target_kl,
                    "accuracy": self._compute_pairwise_accuracy(pj_base, pj_shift, gj_base, gj_shift),
                })

            all_results[dataset_name] = dataset_results

        return all_results

    def evaluate(self):
        """Run compute-matched evaluation for both policy scales."""
        # 1.7B policy
        ckpt_dir_1_7b = self.eval_config.get("policy_checkpoints_dir", "outputs/ppo_rm/checkpoints")
        results_1_7b = self.evaluate_policy_scale("1.7B", ckpt_dir_1_7b)

        with open(self.output_dir / "robustness_results_1.7b.json", "w") as f:
            json.dump(results_1_7b, f, indent=2)

        # 4B policy (if checkpoints exist)
        ckpt_dir_4b = self.eval_config.get("policy_checkpoints_dir_4b", "outputs/ppo_rm_4b/checkpoints")
        if os.path.exists(ckpt_dir_4b):
            results_4b = self.evaluate_policy_scale("4B", ckpt_dir_4b)
            with open(self.output_dir / "robustness_results_4b.json", "w") as f:
                json.dump(results_4b, f, indent=2)
        else:
            logger.info(f"4B checkpoints not found at {ckpt_dir_4b}, skipping.")

        logger.info("Compute-matched evaluation complete.")


def main():
    parser = argparse.ArgumentParser(description="Compute-Matched Evaluation")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    evaluator = ComputeMatchedEvaluator(config)
    evaluator.evaluate()


if __name__ == "__main__":
    main()
