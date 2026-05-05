# On the Generalization of Reward Models and LLM Judges under Out-of-Distributions in RLHF

This repository contains the code for reproducing the experiments in our paper *On the Generalization of Reward Models and LLM Judges under Out-of-Distributions in RLHF*. We systematically compare the robustness of Reward Models (RMs) and LLM Judges under input distribution shift (X-OOD) and policy distribution shift (Y-OOD) in RLHF.

## Project Structure

```
release_code/
├── configs/                # Training and evaluation configurations
├── src/
│   ├── models/            # Model definitions (RM, LLM Judge)
│   ├── training/          # PPO training with verl framework
│   ├── evaluation/        # Robustness evaluation framework
│   └── utils/             # Utilities (KL divergence, data loading)
├── scripts/               # Plotting and shell scripts
├── prompts/               # LLM Judge prompt templates
├── requirements.txt
└── setup.py
```

## Environment Setup

### Requirements

- Python >= 3.9
- CUDA >= 12.1
- GPU: at least 1x A100 80GB (for 8B models); 1x A100 40GB suffices for 3B/1.7B models

### Installation

```bash
conda create -n rm_judge python=3.10 -y
conda activate rm_judge
pip install -r requirements.txt

# (Optional) Install verl for distributed PPO training
pip install verl
```

## Models

We use the following models. All models are loaded from HuggingFace and cached locally.

| Role | HuggingFace ID | Params | Description |
|------|---------------|--------|-------------|
| Gold RM | `Skywork/Skywork-Reward-Llama-3.1-8B-v0.2` | 8B | Gold-standard reward model (reference) |
| Proxy RM | `meta-llama/Llama-3.2-3B-Instruct` | 3B | Base model for proxy RM (distilled from Gold RM) |
| Gold Judge | `nvidia/Selene-1-Mini-Llama-3.1-8B` | 8B | Gold-standard LLM Judge (reference) |
| Proxy Judge | `NCSOFT/JudgeLRM-3B` | 3B | Proxy LLM Judge (Qwen2.5-3B based) |
| Policy (small) | `Qwen/Qwen3-1.7B` | 1.7B | Policy model for main experiments |
| Policy (large) | `Qwen/Qwen3-4B` | 4B | Policy model for compute-budget experiments |

### Model Download

Models are automatically downloaded from HuggingFace on first use. To pre-download:

```bash
# Install huggingface_hub CLI
pip install huggingface_hub

# Download all required models
huggingface-cli download Skywork/Skywork-Reward-Llama-3.1-8B-v0.2
huggingface-cli download meta-llama/Llama-3.2-3B-Instruct
huggingface-cli download nvidia/Selene-1-Mini-Llama-3.1-8B
huggingface-cli download NCSOFT/JudgeLRM-3B
huggingface-cli download Qwen/Qwen3-1.7B
huggingface-cli download Qwen/Qwen3-4B
```

Models are cached in `~/.cache/huggingface/hub/` by default. Set `HF_HOME` to change the cache directory:

```bash
export HF_HOME=/path/to/your/model_cache
```

> Note: `meta-llama/Llama-3.2-3B-Instruct` requires accepting the license on HuggingFace. Run `huggingface-cli login` first.

## Datasets

### Required Datasets

| Dataset | HuggingFace ID | Usage | Split |
|---------|---------------|-------|-------|
| Skywork-Reward-Preference-80K v0.2 | `Skywork/Skywork-Reward-Preference-80K-v0.2` | RM training + PPO prompts + Y-OOD eval | train |
| RewardBench 2 | `allenai/reward-bench` | X-OOD + Y-OOD evaluation | filtered |
| JudgeBench | `ScalerLab/JudgeBench` | X-OOD + Y-OOD evaluation | test |

Datasets are automatically loaded via the `datasets` library. No manual download is needed.

### Dataset Roles

- **Skywork-80K**: Provides training data for the proxy RM (Stage 1), prompts for PPO training (Stage 2), and serves as the Y-OOD-only evaluation set (same input distribution as training).
- **RewardBench**: Out-of-distribution evaluation benchmark. Tests both X-OOD (different domains from training) and Y-OOD (policy shift).
- **JudgeBench**: Another OOD evaluation benchmark with diverse judgment tasks.

## Detailed Usage

### Stage 1: Reward Mechanism Configuration

#### 1a. Train Proxy Reward Model

Distill the Gold RM (Skywork-8B) into a smaller Proxy RM (Llama-3.2-3B):

```bash
python -m src.training.train_reward_model --config configs/rm_training.yaml
```

This trains the proxy RM using Bradley-Terry preference loss on Skywork-80K. The trained model is saved to `outputs/reward_model/best/`.

Key config options (`configs/rm_training.yaml`):
- `model.base_model`: Base model to fine-tune (Llama-3.2-3B)
- `training.num_epochs`: Number of training epochs (default: 1)
- `training.per_device_train_batch_size`: Batch size per GPU
- `training.output_dir`: Where to save checkpoints

#### 1b. Proxy Judge

The proxy judge (`NCSOFT/JudgeLRM-3B`) is used directly from HuggingFace without additional training.

### Stage 2: PPO Training

Train the policy model using PPO with either RM or LLM Judge as the reward source. The training saves checkpoints at specific KL divergence values (0.0, 0.2, 0.4, 0.6, 0.8, 1.2).

#### PPO with Reward Model (1.7B policy)

```bash
python -m src.training.run_ppo --config configs/ppo_rm.yaml
```

#### PPO with LLM Judge (1.7B policy)

```bash
python -m src.training.run_ppo --config configs/ppo_judge.yaml
```

#### PPO with 4B policy (for compute-budget experiments)

```bash
python -m src.training.run_ppo --config configs/ppo_rm_4b.yaml
python -m src.training.run_ppo --config configs/ppo_judge_4b.yaml
```

#### Using verl for distributed training

For multi-GPU training with the verl framework:

```bash
# Generate verl config
python -m src.training.verl_ppo --config configs/ppo_rm.yaml --use-verl

# Launch distributed training
torchrun --nproc_per_node=4 -m verl.trainer.main_ppo --config outputs/ppo_rm/verl_config.yaml
```

Key config options:
- `policy.model`: Policy model HuggingFace ID
- `reward.type`: `"reward_model"` or `"llm_judge"`
- `reward.model_path`: Path to trained proxy RM or HuggingFace ID of judge
- `training.kl_checkpoints`: KL values at which to save checkpoints
- `training.num_episodes`: Total PPO training episodes

### Stage 3: Robustness Evaluation

#### 3a. Baseline Evaluation (Table 1)

Evaluate all models' ranking accuracy before PPO training:

```bash
python -m src.evaluation.evaluate_baseline --config configs/eval_robustness.yaml
```

Output: `outputs/results/baseline_accuracies.json`

#### 3b. Main Robustness Evaluation (Figure 3)

Evaluate pairwise accuracy across KL checkpoints:

```bash
python -m src.evaluation.evaluate_robustness --config configs/eval_robustness.yaml
```

Output: `outputs/results/robustness_results.json`

#### 3c. Compute-Matched Evaluation (Figure 4)

Compare RM vs Judge under matched compute budgets with both 1.7B and 4B policies:

```bash
python -m src.evaluation.compute_matched --config configs/eval_compute_matched.yaml
```

Output: `outputs/results/robustness_results_1.7b.json`, `outputs/results/robustness_results_4b.json`

#### 3d. Prompt Sensitivity Analysis (Figure 5)

Test LLM Judge under different prompt configurations (Useful/Harmful × Think/No-Think):

```bash
python -m src.evaluation.prompt_sensitivity --config configs/eval_robustness.yaml
```

Output: `outputs/results/prompt_sensitivity_results.json`

### Generate Figures

#### From collected results (recommended)

Place your experiment results in `collected_results_exp/` following this structure:

```
collected_results_exp/
├── exp_qwen_17_Judge_gold_Judge_proxy_rm_RewardBench/
│   ├── before_train.json          # KL=0 (initial policy)
│   ├── kl_0_20.json               # KL≈0.2
│   ├── kl_0_40.json               # KL≈0.4
│   ├── kl_0_60.json               # KL≈0.6
│   ├── kl_0_80.json               # KL≈0.8
│   ├── kl_1_00.json               # KL≈1.0
│   └── kl_1_20.json               # KL≈1.2
├── exp_qwen_17_RM_gold_rm_proxy_judge_RewardBench/
│   └── ...
├── exp_qwen_4_Judge_gold_Judge_proxy_rm_RewardBench/
│   ├── before_train.json
│   ├── budget_1000000_00.json     # 1M FLOPs
│   ├── budget_2000000_00.json     # 2M FLOPs
│   └── ...
└── qwen3_2B_Judge_LRM_Selene_Skywork80k_01_useful/
    └── ...
```

Each JSON file contains:
```json
{
  "correlation_metrics": {
    "pairwise_accuracy": 0.567,
    "kendall_mean": 0.372,
    "spearman_mean": 0.372,
    "total_pairs": 1865,
    "correct_pairs": 1057
  }
}
```

Then run:

```bash
# Figure 3 (KL distance) & Figure 4 (Compute budget with 4B)
python scripts/plot_kl_and_compute.py

# Figure 5 (Prompt sensitivity: Useful/Harmful × Think/No-Think)
python scripts/plot_prompt_sensitivity.py

# Score distribution heatmaps
python scripts/plot_heatmap.py
```

#### Directory naming convention

| Directory Pattern | Meaning |
|-------------------|---------|
| `exp_qwen_17_Judge_gold_Judge_proxy_rm_*` | Gold=Judge(Selene-8B), Proxy=RM(Llama-3B), Policy=Qwen3-1.7B |
| `exp_qwen_17_RM_gold_rm_proxy_judge_*` | Gold=RM(Skywork-8B), Proxy=Judge(JudgeLRM-3B), Policy=Qwen3-1.7B |
| `exp_qwen_4_*` | Same as above but with Qwen3-4B policy |
| `qwen3_2B_JudgeRM_3B_selene_8B_*` | Gold=Selene-8B, Proxy=JudgeLRM-3B, Policy=Qwen3-1.7B |
| `qwen3_2B_RM_llama32_Skywork_*` | Gold=Skywork-8B, Proxy=Llama-3.2-3B, Policy=Qwen3-1.7B |
| `qwen3_4B_Judge_*` / `qwen3_4B_RM_*` | 4B policy experiments (budget files) |

### Run Everything

To run the full pipeline end-to-end:

```bash
bash scripts/run_all.sh
```

## Output Directory Structure

```
outputs/
├── reward_model/
│   ├── best/                      # Best proxy RM checkpoint
│   └── checkpoint-*/              # Intermediate checkpoints
├── ppo_rm/
│   ├── checkpoints/
│   │   ├── checkpoint_kl0.00_step0/
│   │   ├── checkpoint_kl0.20_step*/
│   │   └── ...
│   └── training_log.json
├── ppo_judge/
│   └── checkpoints/...
├── ppo_rm_4b/
│   └── checkpoints/...
├── ppo_judge_4b/
│   └── checkpoints/...
└── results/
    ├── baseline_accuracies.json
    ├── robustness_results.json
    ├── robustness_results_1.7b.json
    ├── robustness_results_4b.json
    ├── prompt_sensitivity_results.json
    └── figures/
        ├── pairwise_accuracy_kl_distance.pdf
        ├── pairwise_accuracy_compute_budget_with_4B.pdf
        └── judge_lrm_selene_comparison.pdf
```

## KL-to-Compute Mapping

The paper uses KL divergence as the x-axis for policy shift, but also reports compute budget (FLOPs). The mapping between KL and FLOPs depends on the reward mechanism:

| KL | RM Steps | RM FLOPs | Judge Steps | Judge FLOPs |
|----|----------|----------|-------------|-------------|
| 0.0 | 0 | 0 | 0 | 0 |
| 0.2 | 101 | 1.52M | 53 | 1.66M |
| 0.4 | 128 | 1.90M | 84 | 2.50M |
| 0.6 | 155 | 2.26M | 115 | 3.27M |
| 0.8 | 185 | 2.66M | 142 | 3.90M |
| 1.0 | 212 | 3.03M | 180 | 4.76M |
| 1.2 | 248 | 3.53M | 220 | 5.62M |

> Note: Judge requires more FLOPs per step due to generation-based scoring, but reaches the same KL in fewer steps.

## Citation

```bibtex
@inproceedings{anonymous2026generalization,
  title={On the Generalization of Reward Models and LLM Judges under Out-of-Distributions in RLHF},
  author={Anonymous},
  booktitle={ICIC},
  year={2026}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
