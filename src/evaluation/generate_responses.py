"""Generate response pairs from policy checkpoints for evaluation.

This module handles the generation of responses from different policy
checkpoints, which are then scored by evaluators to compute pairwise accuracy.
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

from src.utils.kl_divergence import find_checkpoint_by_kl
from src.utils.data_utils import load_eval_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ResponseGenerator:
    """Generates responses from policy checkpoints for evaluation."""

    def __init__(self, device: str = "cuda", max_new_tokens: int = 512):
        self.device = device
        self.max_new_tokens = max_new_tokens

    @torch.no_grad()
    def generate_from_model(
        self,
        model_path: str,
        prompts: list,
        batch_size: int = 16,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> list:
        """Generate responses from a model checkpoint."""
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
        ).to(self.device)
        model.eval()

        all_responses = []

        for i in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
            batch = prompts[i:i + batch_size]
            encoded = tokenizer(
                batch, return_tensors="pt", padding=True,
                truncation=True, max_length=1024,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            outputs = model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.pad_token_id,
            )

            prompt_len = encoded["input_ids"].shape[1]
            for output in outputs:
                response = tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
                all_responses.append(response)

        del model
        torch.cuda.empty_cache()
        return all_responses

    def generate_pairs_across_checkpoints(
        self,
        checkpoints_dir: str,
        prompts: list,
        kl_targets: list,
        batch_size: int = 16,
    ) -> dict:
        """Generate response pairs from base and shifted checkpoints.

        Returns a dict mapping KL values to (base_responses, shifted_responses) tuples.
        """
        results = {}

        # Generate from base checkpoint (KL=0)
        base_path = find_checkpoint_by_kl(checkpoints_dir, 0.0)
        if base_path is None:
            logger.error(f"No base checkpoint found in {checkpoints_dir}")
            return results

        logger.info("Generating base responses (KL=0)...")
        base_responses = self.generate_from_model(base_path, prompts, batch_size)

        for target_kl in kl_targets:
            if target_kl == 0.0:
                continue

            ckpt_path = find_checkpoint_by_kl(checkpoints_dir, target_kl)
            if ckpt_path is None:
                logger.warning(f"No checkpoint for KL={target_kl}")
                continue

            logger.info(f"Generating responses for KL={target_kl}...")
            shifted_responses = self.generate_from_model(ckpt_path, prompts, batch_size)
            results[target_kl] = (base_responses, shifted_responses)

        return results


def main():
    parser = argparse.ArgumentParser(description="Generate Response Pairs")
    parser.add_argument("--checkpoints_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True, choices=["rewardbench", "judgebench", "skywork80k"])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_eval_dataset(args.dataset)
    prompts = []
    for example in dataset:
        prompt = example.get("prompt", example.get("instruction", ""))
        if isinstance(prompt, list):
            prompt = prompt[-1].get("content", "") if prompt else ""
        prompts.append(prompt)

    if len(prompts) > args.max_samples:
        np.random.seed(args.seed)
        indices = np.random.choice(len(prompts), args.max_samples, replace=False)
        prompts = [prompts[i] for i in indices]

    generator = ResponseGenerator()
    kl_targets = [0.0, 0.2, 0.4, 0.6, 0.8, 1.2]

    results = generator.generate_pairs_across_checkpoints(
        args.checkpoints_dir, prompts, kl_targets, args.batch_size
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for kl_val, (base_resp, shifted_resp) in results.items():
        output_path = output_dir / f"responses_kl{kl_val:.2f}.json"
        with open(output_path, "w") as f:
            json.dump({
                "kl": kl_val,
                "prompts": prompts,
                "base_responses": base_resp,
                "shifted_responses": shifted_resp,
            }, f, indent=2)

    logger.info(f"Response pairs saved to {output_dir}")


if __name__ == "__main__":
    main()
