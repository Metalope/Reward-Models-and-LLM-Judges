#!/bin/bash
# Run PPO training with 4B policy model for compute budget experiments
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "PPO Training with RM (4B policy)"
python -m src.training.run_ppo \
    --config configs/ppo_rm.yaml \
    --override policy.model=Qwen/Qwen3-4B \
    --override training.output_dir=outputs/ppo_rm_4b

echo "PPO Training with Judge (4B policy)"
python -m src.training.run_ppo \
    --config configs/ppo_judge.yaml \
    --override policy.model=Qwen/Qwen3-4B \
    --override training.output_dir=outputs/ppo_judge_4b
