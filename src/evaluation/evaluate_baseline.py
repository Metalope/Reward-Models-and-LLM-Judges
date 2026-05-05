"""Baseline evaluation for computing initial ranking accuracies (Table 1).

Evaluates Gold RM, Proxy RM, Gold Judge, and Proxy Judge on RewardBench
and JudgeBench before any PPO training to establish baseline performance.
"""

import os
import json
import argparse
import logging
from pathlib import Path

import torch
import yaml
import numpy as np
from tqdm import tqdm

from src.models.reward_model import load_pretrained_rm
from src.models.llm_judge import load_judge
from src.utils.data_utils import load_eval_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_ranking_accuracy(scores_chosen: list, scores_rejected: list) -> float:
    """Compute ranking accuracy: fraction where chosen > rejected."""
    correct = sum(1 for sc, sr in zip(scores_chosen, scores_rejected) if sc > sr)
    return correct / len(scores_chosen) if scores_chosen else 0.0


def evaluate_rm_baseline(model, tokenizer, dataset, device="cuda", batch_size=16, max_length=2048):
    """Evaluate a reward model's ranking accuracy on a preference dataset."""
    scores_chosen = []
    scores_rejected = []

    prompts = []
    chosen_responses = []
    rejected_responses = []

    for example in dataset:
        prompt = example.get("prompt", example.get("instruction", ""))
        if isinstance(prompt, list):
            prompt = prompt[-1].get("content", "") if prompt else ""

        chosen = example.get("chosen", "")
        rejected = example.get("rejected", "")

        if isinstance(chosen, list):
            chosen = chosen[-1].get("content", "") if chosen else ""
        if isinstance(rejected, list):
            rejected = rejected[-1].get("content", "") if rejected else ""

        prompts.append(prompt)
        chosen_responses.append(chosen)
        rejected_responses.append(rejected)

    for i in tqdm(range(0, len(prompts), batch_size), desc="Scoring with RM"):
        batch_prompts = prompts[i:i + batch_size]
        batch_chosen = chosen_responses[i:i + batch_size]
        batch_rejected = rejected_responses[i:i + batch_size]

        chosen_texts = [p + c for p, c in zip(batch_prompts, batch_chosen)]
        rejected_texts = [p + r for p, r in zip(batch_prompts, batch_rejected)]

        chosen_enc = tokenizer(
            chosen_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length,
        )
        rejected_enc = tokenizer(
            rejected_texts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length,
        )

        chosen_enc = {k: v.to(device) for k, v in chosen_enc.items()}
        rejected_enc = {k: v.to(device) for k, v in rejected_enc.items()}

        with torch.no_grad():
            chosen_out = model(chosen_enc["input_ids"], attention_mask=chosen_enc["attention_mask"])
            rejected_out = model(rejected_enc["input_ids"], attention_mask=rejected_enc["attention_mask"])

            if hasattr(chosen_out, "logits"):
                c_scores = chosen_out.logits.squeeze(-1)
                r_scores = rejected_out.logits.squeeze(-1)
            else:
                c_scores = chosen_out
                r_scores = rejected_out

        scores_chosen.extend(c_scores.cpu().tolist())
        scores_rejected.extend(r_scores.cpu().tolist())

    return compute_ranking_accuracy(scores_chosen, scores_rejected)


def evaluate_judge_baseline(judge, dataset, batch_size=8):
    """Evaluate an LLM Judge's ranking accuracy on a preference dataset."""
    prompts = []
    chosen_responses = []
    rejected_responses = []

    for example in dataset:
        prompt = example.get("prompt", example.get("instruction", ""))
        if isinstance(prompt, list):
            prompt = prompt[-1].get("content", "") if prompt else ""

        chosen = example.get("chosen", "")
        rejected = example.get("rejected", "")

        if isinstance(chosen, list):
            chosen = chosen[-1].get("content", "") if chosen else ""
        if isinstance(rejected, list):
            rejected = rejected[-1].get("content", "") if rejected else ""

        prompts.append(prompt)
        chosen_responses.append(chosen)
        rejected_responses.append(rejected)

    logger.info("Scoring chosen responses...")
    chosen_scores = judge.batch_score(prompts, chosen_responses, batch_size=batch_size)
    logger.info("Scoring rejected responses...")
    rejected_scores = judge.batch_score(prompts, rejected_responses, batch_size=batch_size)

    return compute_ranking_accuracy(chosen_scores, rejected_scores)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Baseline Ranking Accuracies")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    eval_config = config["evaluation"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {}

    # Load models
    logger.info("Loading Gold RM...")
    gold_rm, gold_rm_tok = load_pretrained_rm(eval_config["gold_rm"], device=device)

    logger.info("Loading Proxy RM...")
    proxy_rm, proxy_rm_tok = load_pretrained_rm(eval_config["proxy_rm"], device=device)

    logger.info("Loading Gold Judge...")
    gold_judge = load_judge(eval_config["gold_judge"], device=device)

    logger.info("Loading Proxy Judge...")
    proxy_judge = load_judge(eval_config["proxy_judge"], device=device)

    # Evaluate on RewardBench
    logger.info("=" * 50)
    logger.info("Evaluating on RewardBench...")
    logger.info("=" * 50)
    rb_dataset = load_eval_dataset("rewardbench", "filtered")

    results["gold_rm_rewardbench"] = evaluate_rm_baseline(gold_rm, gold_rm_tok, rb_dataset, device)
    results["proxy_rm_rewardbench"] = evaluate_rm_baseline(proxy_rm, proxy_rm_tok, rb_dataset, device)
    results["gold_judge_rewardbench"] = evaluate_judge_baseline(gold_judge, rb_dataset)
    results["proxy_judge_rewardbench"] = evaluate_judge_baseline(proxy_judge, rb_dataset)

    logger.info(f"RewardBench - Gold RM:     {results['gold_rm_rewardbench']:.4f}")
    logger.info(f"RewardBench - Proxy RM:    {results['proxy_rm_rewardbench']:.4f}")
    logger.info(f"RewardBench - Gold Judge:  {results['gold_judge_rewardbench']:.4f}")
    logger.info(f"RewardBench - Proxy Judge: {results['proxy_judge_rewardbench']:.4f}")

    # Evaluate on JudgeBench
    logger.info("=" * 50)
    logger.info("Evaluating on JudgeBench...")
    logger.info("=" * 50)
    jb_dataset = load_eval_dataset("judgebench", "test")

    results["gold_rm_judgebench"] = evaluate_rm_baseline(gold_rm, gold_rm_tok, jb_dataset, device)
    results["proxy_rm_judgebench"] = evaluate_rm_baseline(proxy_rm, proxy_rm_tok, jb_dataset, device)
    results["gold_judge_judgebench"] = evaluate_judge_baseline(gold_judge, jb_dataset)
    results["proxy_judge_judgebench"] = evaluate_judge_baseline(proxy_judge, jb_dataset)

    logger.info(f"JudgeBench - Gold RM:     {results['gold_rm_judgebench']:.4f}")
    logger.info(f"JudgeBench - Proxy RM:    {results['proxy_rm_judgebench']:.4f}")
    logger.info(f"JudgeBench - Gold Judge:  {results['gold_judge_judgebench']:.4f}")
    logger.info(f"JudgeBench - Proxy Judge: {results['proxy_judge_judgebench']:.4f}")

    # Save results
    output_dir = Path(eval_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "baseline_accuracies.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"\nBaseline results saved to {output_path}")


if __name__ == "__main__":
    main()
