"""Setup configuration for the package."""

from setuptools import setup, find_packages

setup(
    name="rm-vs-judge-ood",
    version="1.0.0",
    description="On the Generalization of Reward Models and LLM Judges under Out-of-Distributions in RLHF",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.40.0",
        "datasets>=2.18.0",
        "accelerate>=0.28.0",
        "peft>=0.10.0",
        "trl>=0.8.0",
        "vllm>=0.4.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "wandb>=0.16.0",
        "einops>=0.7.0",
        "safetensors>=0.4.0",
    ],
)
