"""Data loading utilities for preference datasets and evaluation benchmarks."""

import os
from typing import Optional
from datasets import load_dataset, Dataset


def load_skywork_preference(
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """Load Skywork-Reward-Preference-80K v0.2 dataset."""
    dataset = load_dataset("Skywork/Skywork-Reward-Preference-80K-v0.2", split=split)

    if max_samples and max_samples < len(dataset):
        dataset = dataset.shuffle(seed=seed).select(range(max_samples))

    return dataset


def load_rewardbench(split: str = "filtered") -> Dataset:
    """Load RewardBench 2 dataset for X-OOD evaluation."""
    dataset = load_dataset("allenai/reward-bench", split=split)
    return dataset


def load_judgebench(split: str = "test") -> Dataset:
    """Load JudgeBench dataset for X-OOD evaluation."""
    dataset = load_dataset("ScalerLab/JudgeBench", split=split)
    return dataset


def format_preference_pair(example: dict, tokenizer) -> dict:
    """Format a preference pair for reward model training.

    Expected input format: {prompt, chosen, rejected}
    """
    prompt = example.get("prompt", "")

    chosen = example.get("chosen", "")
    rejected = example.get("rejected", "")

    # Handle chat format (list of messages)
    if isinstance(chosen, list):
        chosen_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}] + chosen
            if prompt else chosen,
            tokenize=False,
        )
        rejected_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}] + rejected
            if prompt else rejected,
            tokenize=False,
        )
    else:
        chosen_text = f"{prompt}\n{chosen}" if prompt else chosen
        rejected_text = f"{prompt}\n{rejected}" if prompt else rejected

    return {"chosen_text": chosen_text, "rejected_text": rejected_text}


def prepare_ppo_prompts(dataset: Dataset, tokenizer, max_prompt_length: int = 1024) -> list:
    """Extract and tokenize prompts for PPO training."""
    prompts = []
    for example in dataset:
        prompt = example.get("prompt", "")
        if isinstance(prompt, list):
            prompt_text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        else:
            messages = [{"role": "user", "content": prompt}]
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(prompt_text)
    return prompts


def load_eval_dataset(dataset_name: str, split: str = "test") -> Dataset:
    """Load an evaluation dataset by name."""
    loaders = {
        "rewardbench": load_rewardbench,
        "judgebench": load_judgebench,
        "skywork80k": lambda split=split: load_skywork_preference(split=split, max_samples=1000),
    }

    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(loaders.keys())}")

    return loaders[dataset_name](split)
