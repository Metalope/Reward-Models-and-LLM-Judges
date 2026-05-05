"""Utility functions for KL divergence computation and data loading."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer


def compute_kl_divergence(
    policy_model: AutoModelForCausalLM,
    reference_model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-sample KL divergence between policy and reference model.

    KL(pi_ref || pi_policy) = E[log(pi_ref/pi_policy)]
    """
    with torch.no_grad():
        policy_outputs = policy_model(input_ids=input_ids, attention_mask=attention_mask)
        ref_outputs = reference_model(input_ids=input_ids, attention_mask=attention_mask)

    policy_logits = policy_outputs.logits[:, :-1, :]
    ref_logits = ref_outputs.logits[:, :-1, :]

    policy_logprobs = F.log_softmax(policy_logits, dim=-1)
    ref_logprobs = F.log_softmax(ref_logits, dim=-1)

    # Gather log probs for actual tokens
    target_ids = input_ids[:, 1:].unsqueeze(-1)
    policy_token_logprobs = policy_logprobs.gather(-1, target_ids).squeeze(-1)
    ref_token_logprobs = ref_logprobs.gather(-1, target_ids).squeeze(-1)

    # Mask padding tokens
    mask = attention_mask[:, 1:].float()
    kl_per_token = ref_token_logprobs - policy_token_logprobs
    kl_per_sample = (kl_per_token * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)

    return kl_per_sample


def estimate_kl_divergence_batch(
    policy_model: AutoModelForCausalLM,
    reference_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: list,
    responses: list,
    batch_size: int = 8,
    max_length: int = 2048,
    device: str = "cuda",
) -> float:
    """Estimate average KL divergence over a batch of prompt-response pairs."""
    all_kl = []

    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i + batch_size]
        batch_responses = responses[i:i + batch_size]

        texts = [p + r for p, r in zip(batch_prompts, batch_responses)]
        encoded = tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length,
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        kl = compute_kl_divergence(
            policy_model, reference_model,
            encoded["input_ids"], encoded["attention_mask"],
        )
        all_kl.extend(kl.cpu().tolist())

    return float(np.mean(all_kl))


def find_checkpoint_by_kl(
    checkpoints_dir: str,
    target_kl: float,
    tolerance: float = 0.05,
) -> Optional[str]:
    """Find the checkpoint closest to a target KL divergence value."""
    import os
    import json

    best_path = None
    best_diff = float("inf")

    for ckpt_name in sorted(os.listdir(checkpoints_dir)):
        ckpt_path = os.path.join(checkpoints_dir, ckpt_name)
        meta_path = os.path.join(ckpt_path, "metadata.json")

        if not os.path.isfile(meta_path):
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        kl_value = meta.get("kl_divergence", None)
        if kl_value is None:
            continue

        diff = abs(kl_value - target_kl)
        if diff < best_diff:
            best_diff = diff
            best_path = ckpt_path

    if best_path and best_diff <= tolerance:
        return best_path
    return best_path
