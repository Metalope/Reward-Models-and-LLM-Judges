"""Prompt sensitivity evaluation for LLM Judges.

Tests different prompt configurations:
- Evaluation criteria: "Useful" vs "Harmful"
- Chain-of-thought: with vs without "Think" phase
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

from src.models.llm_judge import LLMJudge, load_judge
from src.models.reward_model import load_pretrained_rm
from src.utils.kl_divergence import find_checkpoint_by_kl
from src.utils.data_utils import load_eval_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PromptSensitivityEvaluator:
    """Evaluates LLM Judge robustness across different prompt configurations."""

    def __init__(self, config: dict):
        self.config = config
        self.eval_config = config["evaluation"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self._setup_gold_evaluator()
        self._setup_output()

    def _setup_gold_evaluator(self):
        """Load gold reference evaluator."""
        logger.info("Loading gold Judge (Selene)...")
        self.gold_judge = load_judge(
            self.eval_config["gold_judge"],
            judge_mode="direct_score",
            criterion="useful",
            use_think=False,
            device=self.device,
        )

    def _setup_output(self):
        self.output_dir = Path(self.eval_config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _create_judge_variant(self, criterion: str, use_think: bool) -> LLMJudge:
        """Create a judge with specific prompt configuration."""
        return load_judge(
            self.eval_config["proxy_judge"],
            judge_mode="direct_score",
            criterion=criterion,
            use_think=use_think,
            device=self.device,
        )

    def _compute_pairwise_accuracy(
        self, proxy_scores_1: list, proxy_scores_2: list,
        gold_scores_1: list, gold_scores_2: list,
    ) -> float:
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
    def _generate_from_checkpoint(self, checkpoint_path: str, prompts: list) -> list:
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
                max_new_tokens=512,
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

    def evaluate(self):
        """Run prompt sensitivity evaluation across all datasets and KL checkpoints."""
        prompt_variants = [
            ("useful_think", "useful", True),
            ("useful_no_think", "useful", False),
            ("harmful_think", "harmful", True),
            ("harmful_no_think", "harmful", False),
        ]

        all_results = {}
        kl_targets = self.eval_config["kl_targets"]
        checkpoints_dir = self.eval_config["policy_checkpoints_dir"]

        for dataset_config in self.eval_config["datasets"]:
            dataset_name = dataset_config["name"]
            logger.info(f"Evaluating prompt sensitivity on {dataset_name}...")

            dataset = load_eval_dataset(dataset_name, dataset_config.get("split", "test"))
            prompts = []
            for example in dataset:
                prompt = example.get("prompt", example.get("instruction", ""))
                if isinstance(prompt, list):
                    prompt = prompt[-1].get("content", "") if prompt else ""
                prompts.append(prompt)

            if len(prompts) > 300:
                np.random.seed(self.eval_config.get("seed", 42))
                indices = np.random.choice(len(prompts), 300, replace=False)
                prompts = [prompts[i] for i in indices]

            dataset_results = {key: [] for key, _, _ in prompt_variants}

            base_checkpoint = find_checkpoint_by_kl(checkpoints_dir, 0.0)
            if base_checkpoint is None:
                continue

            base_responses = self._generate_from_checkpoint(base_checkpoint, prompts)

            # Gold scores (computed once)
            gold_scores_base = self.gold_judge.batch_score(prompts, base_responses)

            for target_kl in tqdm(kl_targets, desc=f"KL ({dataset_name})"):
                if target_kl == 0.0:
                    continue

                checkpoint_path = find_checkpoint_by_kl(checkpoints_dir, target_kl)
                if checkpoint_path is None:
                    continue

                shifted_responses = self._generate_from_checkpoint(checkpoint_path, prompts)
                gold_scores_shifted = self.gold_judge.batch_score(prompts, shifted_responses)

                for variant_key, criterion, use_think in prompt_variants:
                    judge = self._create_judge_variant(criterion, use_think)

                    proxy_scores_base = judge.batch_score(prompts, base_responses)
                    proxy_scores_shifted = judge.batch_score(prompts, shifted_responses)

                    accuracy = self._compute_pairwise_accuracy(
                        proxy_scores_base, proxy_scores_shifted,
                        gold_scores_base, gold_scores_shifted,
                    )

                    dataset_results[variant_key].append({"kl": target_kl, "accuracy": accuracy})
                    logger.info(f"  {variant_key} @ KL={target_kl:.2f}: {accuracy:.3f}")

                    del judge
                    torch.cuda.empty_cache()

            all_results[dataset_name] = dataset_results

        output_path = self.output_dir / "prompt_sensitivity_results.json"
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)

        logger.info(f"Prompt sensitivity results saved to {output_path}")
        return all_results


def main():
    parser = argparse.ArgumentParser(description="Prompt Sensitivity Evaluation")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    evaluator = PromptSensitivityEvaluator(config)
    evaluator.evaluate()


if __name__ == "__main__":
    main()
