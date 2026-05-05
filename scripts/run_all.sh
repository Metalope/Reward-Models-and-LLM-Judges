#!/bin/bash
# Run the full experimental pipeline
# Stage 1: Train Reward Model
# Stage 2: PPO Training (RM and Judge)
# Stage 3: Robustness Evaluation

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "=========================================="
echo "Stage 1: Train Proxy Reward Model"
echo "=========================================="
python -m src.training.train_reward_model --config configs/rm_training.yaml

echo "=========================================="
echo "Stage 2a: PPO Training with Reward Model"
echo "=========================================="
python -m src.training.run_ppo --config configs/ppo_rm.yaml

echo "=========================================="
echo "Stage 2b: PPO Training with LLM Judge"
echo "=========================================="
python -m src.training.run_ppo --config configs/ppo_judge.yaml

echo "=========================================="
echo "Stage 3a: Robustness Evaluation"
echo "=========================================="
python -m src.evaluation.evaluate_robustness --config configs/eval_robustness.yaml

echo "=========================================="
echo "Stage 3b: Compute-Matched Evaluation"
echo "=========================================="
python -m src.evaluation.compute_matched --config configs/eval_robustness.yaml

echo "=========================================="
echo "Stage 3c: Prompt Sensitivity Analysis"
echo "=========================================="
python -m src.evaluation.prompt_sensitivity --config configs/eval_robustness.yaml

echo "=========================================="
echo "Generate Figures"
echo "=========================================="
python -m src.evaluation.plot_results --results_dir outputs/results

echo "Done! Results saved to outputs/results/"
