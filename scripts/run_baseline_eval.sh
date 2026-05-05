#!/bin/bash
# Evaluate baseline ranking accuracies (Table 1 in paper)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

python -m src.evaluation.evaluate_baseline --config configs/eval_robustness.yaml
