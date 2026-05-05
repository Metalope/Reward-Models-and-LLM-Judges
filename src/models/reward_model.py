"""Reward Model with Bradley-Terry preference learning objective."""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel


class RewardModel(nn.Module):
    """Reward model that maps prompt-response pairs to scalar rewards.

    Architecture: pretrained LLM + linear projection head on last token hidden state.
    Trained with Bradley-Terry pairwise preference loss.
    """

    def __init__(self, base_model_name: str, use_flash_attention: bool = True):
        super().__init__()
        attn_impl = "flash_attention_2" if use_flash_attention else "eager"
        self.model = AutoModel.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            trust_remote_code=True,
        )
        hidden_size = self.model.config.hidden_size
        self.reward_head = nn.Linear(hidden_size, 1, bias=False)
        self.reward_head.to(torch.bfloat16)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state

        # Pool on the last non-padding token
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        pooled = last_hidden[batch_indices, seq_lengths]

        reward = self.reward_head(pooled).squeeze(-1)
        return reward

    def get_reward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(input_ids, attention_mask)


class BradleyTerryLoss(nn.Module):
    """Bradley-Terry pairwise preference loss for reward model training.

    L = -E[log(sigma(r(x, y+) - r(x, y-)))]
    """

    def forward(self, chosen_rewards: torch.Tensor, rejected_rewards: torch.Tensor) -> torch.Tensor:
        return -torch.nn.functional.logsigmoid(chosen_rewards - rejected_rewards).mean()


def load_reward_model(model_path: str, device: str = "cuda") -> tuple:
    """Load a trained reward model for inference."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = RewardModel(model_path, use_flash_attention=True)
    model.eval()
    model.to(device)
    return model, tokenizer


def load_pretrained_rm(model_name: str, device: str = "cuda") -> tuple:
    """Load a pretrained reward model from HuggingFace (e.g., Skywork-Reward).

    These models typically use AutoModelForSequenceClassification or custom architectures.
    """
    from transformers import AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        num_labels=1,
    )
    model.eval()
    model.to(device)
    return model, tokenizer
