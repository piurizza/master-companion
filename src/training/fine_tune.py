"""QLoRA fine-tuning script for game manual knowledge.

Usage:
    python -m src.training.fine_tune --dataset data/dataset.jsonl --base-model meta-llama/Llama-3.1-8B-Instruct --output models/fabula-ultima-lora
"""

import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
import torch


def load_dataset_from_jsonl(path: str) -> Dataset:
    """Load instruction-tuning dataset from JSONL."""
    records = []
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            if not record.get("output"):
                continue  # Skip entries without responses
            records.append(record)

    if not records:
        raise ValueError(
            f"No complete records in {path}. "
            "Ensure 'output' fields are filled before fine-tuning."
        )
    return Dataset.from_list(records)


def format_prompt(record: dict[str, str]) -> str:
    """Format an instruction record into a training prompt."""
    instruction = record["instruction"]
    context = record.get("input", "")
    response = record["output"]

    if context:
        return (
            f"### Istruzione:\n{instruction}\n\n"
            f"### Contesto:\n{context}\n\n"
            f"### Risposta:\n{response}"
        )
    return f"### Istruzione:\n{instruction}\n\n### Risposta:\n{response}"


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning on game manual data")
    parser.add_argument("--dataset", required=True, help="Path to JSONL dataset")
    parser.add_argument(
        "--base-model",
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="HuggingFace model ID",
    )
    parser.add_argument("--output", required=True, help="Output directory for LoRA adapter")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--lora-rank", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (default: 32)")
    args = parser.parse_args()

    print(f"Loading dataset from {args.dataset}...")
    dataset = load_dataset_from_jsonl(args.dataset)
    print(f"  {len(dataset)} training examples")

    # 4-bit quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading base model: {args.base_model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA config
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Tokenize
    def tokenize(example: dict[str, str]) -> dict[str, list[int]]:
        text = format_prompt(example)
        tokens = tokenizer(text, truncation=True, max_length=2048, padding="max_length")
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = dataset.map(tokenize, remove_columns=dataset.column_names)

    # Training
    output_dir = Path(args.output)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
    )

    print("Starting fine-tuning...")
    trainer.train()

    print(f"Saving LoRA adapter to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Done! Merge adapter and convert to GGUF for inference.")


if __name__ == "__main__":
    main()
