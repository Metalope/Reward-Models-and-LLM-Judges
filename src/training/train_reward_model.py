"""Reward Model training with Bradley-Terry preference loss and distillation."""

import os
import json
import argparse
import logging
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from accelerate import Accelerator
from tqdm import tqdm

from src.models.reward_model import RewardModel, BradleyTerryLoss
from src.utils.data_utils import load_skywork_preference, format_preference_pair

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PreferenceDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, tokenizer, max_length=2048):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        formatted = format_preference_pair(example, self.tokenizer)

        chosen_enc = self.tokenizer(
            formatted["chosen_text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        rejected_enc = self.tokenizer(
            formatted["rejected_text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "chosen_input_ids": chosen_enc["input_ids"].squeeze(0),
            "chosen_attention_mask": chosen_enc["attention_mask"].squeeze(0),
            "rejected_input_ids": rejected_enc["input_ids"].squeeze(0),
            "rejected_attention_mask": rejected_enc["attention_mask"].squeeze(0),
        }


def train_reward_model(config: dict):
    accelerator = Accelerator(mixed_precision="bf16")

    model_config = config["model"]
    train_config = config["training"]
    data_config = config["data"]

    tokenizer = AutoTokenizer.from_pretrained(model_config["base_model"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info(f"Loading base model: {model_config['base_model']}")
    model = RewardModel(
        model_config["base_model"],
        use_flash_attention=model_config.get("use_flash_attention", True),
    )

    dataset = load_skywork_preference(
        split=data_config.get("train_split", "train"),
        max_samples=data_config.get("max_samples"),
        seed=data_config.get("seed", 42),
    )

    train_dataset = PreferenceDataset(dataset, tokenizer, model_config.get("max_length", 2048))
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config["per_device_train_batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=train_config.get("weight_decay", 0.01),
    )

    num_training_steps = (
        len(train_loader) * train_config["num_epochs"]
        // train_config.get("gradient_accumulation_steps", 1)
    )
    warmup_steps = int(num_training_steps * train_config.get("warmup_ratio", 0.05))

    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, num_training_steps)
    loss_fn = BradleyTerryLoss()

    model, optimizer, train_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, scheduler
    )

    output_dir = Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    best_loss = float("inf")
    grad_accum_steps = train_config.get("gradient_accumulation_steps", 1)

    for epoch in range(train_config["num_epochs"]):
        model.train()
        epoch_loss = 0.0

        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=not accelerator.is_main_process)
        for step, batch in enumerate(progress):
            chosen_rewards = model(batch["chosen_input_ids"], batch["chosen_attention_mask"])
            rejected_rewards = model(batch["rejected_input_ids"], batch["rejected_attention_mask"])

            loss = loss_fn(chosen_rewards, rejected_rewards)
            loss = loss / grad_accum_steps
            accelerator.backward(loss)

            if (step + 1) % grad_accum_steps == 0:
                accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                epoch_loss += loss.item() * grad_accum_steps

                if global_step % train_config.get("logging_steps", 10) == 0:
                    avg_loss = epoch_loss / (global_step + 1)
                    progress.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

                if global_step % train_config.get("save_steps", 500) == 0:
                    save_path = output_dir / f"checkpoint-{global_step}"
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        unwrapped = accelerator.unwrap_model(model)
                        torch.save(unwrapped.state_dict(), save_path / "model.pt")
                        tokenizer.save_pretrained(save_path)
                        logger.info(f"Saved checkpoint at step {global_step}")

        avg_epoch_loss = epoch_loss / max(global_step, 1)
        logger.info(f"Epoch {epoch+1} average loss: {avg_epoch_loss:.4f}")

        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            best_path = output_dir / "best"
            best_path.mkdir(parents=True, exist_ok=True)
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                torch.save(unwrapped.state_dict(), best_path / "model.pt")
                tokenizer.save_pretrained(best_path)
                with open(best_path / "training_info.json", "w") as f:
                    json.dump({"epoch": epoch + 1, "loss": best_loss, "global_step": global_step}, f)

    logger.info(f"Training complete. Best loss: {best_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train Reward Model")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train_reward_model(config)


if __name__ == "__main__":
    main()
