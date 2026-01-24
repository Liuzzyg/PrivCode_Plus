"""
PrivCode++ Unconditional Training Script

This is a simplified version that:
- Uses code-only data (same as PrivCode++ latent version, drops prompts)
- Trains with CE + KL loss only (no VAE, no alignment, no latent variables)
- Same KL scheduling as PrivCode++ latent version (lambda from max to min)

Key differences from other versions:
- vs PrivCode (finetune_astdp.py): Drops prompts from data (code-only)
- vs PrivCode++ (finetune_astdp_latent.py): No latent variables/encoders

Use case: Unconditional code generation, then extract prompts with a separate model
"""

import argparse
import os
import json
import torch
import pdb
import pandas as pd
from accelerate import Accelerator
from datasets import load_dataset, load_from_disk, Features, Value
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
import torch.distributed
from torch.utils.data import IterableDataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainingArguments, logging, set_seed
from transformers import TrainerCallback, TrainerState, TrainerControl
from transformers.optimization import get_linear_schedule_with_warmup
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from fastDP import PrivacyEngine, PrivacyEngine_Distributed_Stage_2_and_3

from trainer.trainer_deepspeed_astdp_uncond import Trainer
from compiled_args import (PrivacyArguments, TrainingArguments)
from deepspeed.ops.adam import DeepSpeedCPUAdam


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="deepseek-ai/deepseek-coder-1.3b-instruct")
    parser.add_argument("--dataset_name", type=str, default="ise-uiuc/Magicoder-OSS-Instruct-75K")
    parser.add_argument("--subset", type=str)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--size_valid_set", type=int, default=1000)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle_buffer", type=int, default=5000)

    parser.add_argument("--input_column_name", type=str, default="problem")
    parser.add_argument("--output_column_name", type=str, default="solution")
    parser.add_argument("--seq_length", type=int, default=1024)
    parser.add_argument("--max_steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)

    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--num_warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=0.05)

    parser.add_argument("--deepspeed_config", type=str, default=None)
    parser.add_argument("--multi_gpus", action="store_true")
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--no_fp16", action="store_false")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=".../checkpoints/uncond")
    parser.add_argument("--log_freq", default=1, type=int)
    parser.add_argument("--eval_freq", default=1, type=int)
    parser.add_argument("--save_freq", default=5, type=int)
    parser.add_argument("--save_freq_epoch", default=1, type=int)

    # KL scheduling (same as PrivCode++ latent version)
    parser.add_argument("--lambda_kl", type=float, default=None)
    parser.add_argument("--kl_step", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.01)  # Decay rate
    parser.add_argument("--min_lambda_kl", type=float, default=0.01)  # Final KL weight
    parser.add_argument("--max_lambda_kl", type=float, default=1.0)  # Initial KL weight

    # DP
    parser.add_argument("--logical_batch_size", type=int, default=256)
    parser.add_argument("--per_example_max_grad_norm", type=float, default=1)
    parser.add_argument("--target_epsilon", type=float, default=10)
    parser.add_argument("--target_delta", type=float, default=1e-5)
    parser.add_argument("--non_private", type=str, default='no')
    parser.add_argument("--clipping_mode", type=str, default='ghost')

    # Resume from checkpoint
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume training from.")

    return parser.parse_args()


def print_trainable_parameters(model):
    """Prints the number of trainable parameters in the model."""
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )


def create_datasets(tokenizer, args):
    """
    Create datasets for unconditional training.

    KEY DIFFERENCE from PrivCode:
    - Only uses code (solution/completion), drops prompt entirely
    - This is the same data processing as PrivCode++ latent version
    """
    if args.dataset_name == 'ise-uiuc/Magicoder-OSS-Instruct-75K':
        dataset = load_dataset(
            args.dataset_name,
            data_dir=args.subset,
            split=args.split,
            num_proc=args.num_workers if not args.streaming else None,
            streaming=args.streaming
        )
        dataset = dataset.train_test_split(test_size=0.74, seed=args.seed)
        train_data = dataset['train']
        valid_data = dataset['test']

        args.input_column_name = "problem"
        args.output_column_name = "solution"

    elif args.dataset_name == 'data/pii_dataset/raw_dataset/pii_instruction_dataset_cleaned.jsonl':
        dataset = load_dataset(
            "json",
            data_files=args.dataset_name,
            split=args.split
        )
        dataset = dataset.train_test_split(train_size=0.99999, seed=args.seed)
        train_data = dataset['train']
        valid_data = dataset['test']

        args.input_column_name = "problem"
        args.output_column_name = "solution"

    elif args.dataset_name == "SafeCoder/data_train_val/train/evol.jsonl":
        dataset = load_dataset(
            "json",
            data_files=args.dataset_name,
            split=args.split
        )
        dataset = dataset.train_test_split(train_size=0.99999, seed=args.seed)
        train_data = dataset['train']
        valid_data = dataset['test']

        args.input_column_name = "instruction"
        args.output_column_name = "output"

    elif args.dataset_name == 'data/oss_instruction/valid_processed_instruction_data_25k.jsonl':
        dataset = load_dataset(
            "json",
            data_files=args.dataset_name,
            split=args.split
        )
        dataset = dataset.train_test_split(train_size=0.74, seed=args.seed)
        train_data = dataset['train']
        valid_data = dataset['test']

        args.input_column_name = "Problem"
        args.output_column_name = "Solution"

    else:
        dataset = load_dataset(
            "json",
            data_files=args.dataset_name,
            split=args.split
        )
        dataset = dataset.train_test_split(test_size=1, seed=args.seed)
        train_data = dataset['train']
        valid_data = dataset['test']

    print(f"Load dataset successfully from {args.dataset_name}!!")
    print(f"Size of the train set: {len(train_data)}. Size of the validation set: {len(valid_data)}")

    def preprocess_function(examples):
        """
        Preprocess for UNCONDITIONAL training:
        - Only use code (output_column_name), completely drop prompts
        - All tokens participate in loss calculation
        """
        result = {
            "input_ids": [],
            "labels": [],
            "attention_mask": []
        }

        pad_token_id = tokenizer.eos_token_id

        # Only tokenize code (completion), ignore prompts entirely
        completions = [examples[args.output_column_name][i] for i in range(len(examples[args.output_column_name]))]
        tokenized_code = tokenizer(completions, truncation=False, padding=False, add_special_tokens=False)

        for code_ids in tokenized_code["input_ids"]:
            # Add EOS token
            code_ids = code_ids + [pad_token_id]

            # All tokens participate in loss (unconditional generation)
            labels = code_ids.copy()

            # Create attention mask
            attention_mask = [1] * len(code_ids)

            # Split into chunks of args.seq_length
            for i in range(0, len(code_ids), args.seq_length):
                seq = code_ids[i: i + args.seq_length]
                lbl = labels[i: i + args.seq_length]
                mask = attention_mask[i: i + args.seq_length]

                # Handle padding for sequences shorter than args.seq_length
                if len(seq) < args.seq_length:
                    padding_length = args.seq_length - len(seq)
                    seq += [pad_token_id] * padding_length
                    lbl += [-100] * padding_length  # Padding tokens don't contribute to loss
                    mask += [0] * padding_length

                result["input_ids"].append(seq)
                result["labels"].append(lbl)
                result["attention_mask"].append(mask)

        return result

    # Process train and validation datasets
    train_dataset = train_data.map(
        preprocess_function,
        batched=True,
        remove_columns=train_data.column_names,
        num_proc=args.num_workers
    )

    valid_dataset = valid_data.map(
        preprocess_function,
        batched=True,
        remove_columns=valid_data.column_names,
        num_proc=args.num_workers
    )

    return train_dataset, valid_dataset, len(train_data)


def run_training(args, tokenizer, train_data, val_data, total_train_data_length):
    print("Loading the model")

    # Load model for training
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        load_in_8bit=True,
        device_map={"": Accelerator().process_index},
    )

    # Load pretrained model for KL divergence (frozen)
    model_pretrain = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        load_in_8bit=True,
        device_map={"": Accelerator().process_index},
    )

    print(type(model))

    model = prepare_model_for_kbit_training(model)
    model_pretrain = prepare_model_for_kbit_training(model_pretrain)

    print(type(model))

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj"
        ]
    )

    model = get_peft_model(model, lora_config)
    model_pretrain = get_peft_model(model_pretrain, lora_config)

    print(type(model))
    print_trainable_parameters(model)

    train_data.start_iteration = 0
    num_GPUs = torch.cuda.device_count()
    print(f"Number of GPUs available: {torch.cuda.device_count()}")
    print(f"Number of GPUs available: {num_GPUs}")

    print("Starting main loop")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        dataloader_drop_last=True,
        evaluation_strategy="steps",
        evaluate_before_training='no',
        save_strategy="steps",
        load_best_model_at_end=True,
        max_steps=args.max_steps,
        eval_steps=args.eval_freq,
        num_train_epochs=args.epochs,
        save_steps=args.save_freq,
        save_epochs=args.save_freq_epoch,
        logging_steps=args.log_freq,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.num_warmup_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=not args.no_fp16,
        bf16=args.bf16,
        weight_decay=args.weight_decay,
        run_name="PrivCode-Uncond",
        report_to="wandb",
        ddp_find_unused_parameters=False,
        disable_tqdm=False,
        deepspeed_config=args.deepspeed_config
    )

    privacy_args = PrivacyArguments(
        per_example_max_grad_norm=args.per_example_max_grad_norm,
        target_epsilon=args.target_epsilon,
        target_delta=args.target_delta,
        non_private=args.non_private,
        clipping_mode=args.clipping_mode
    )

    total_train_batch_size = (
        args.batch_size
        * args.gradient_accumulation_steps
        * num_GPUs
    )

    steps_per_epoch = total_train_data_length // total_train_batch_size
    if steps_per_epoch == 0:
        steps_per_epoch = 1

    if args.max_steps > 0:
        effective_epochs = args.max_steps / steps_per_epoch
    else:
        effective_epochs = args.epochs

    if 'stage1' in args.deepspeed_config:
        privacy_engine = PrivacyEngine(
            module=model,
            batch_size=args.logical_batch_size,
            sample_size=total_train_data_length,
            epochs=effective_epochs,
            max_grad_norm=privacy_args.per_example_max_grad_norm,
            noise_multiplier=privacy_args.noise_multiplier,
            target_epsilon=privacy_args.target_epsilon,
            target_delta=privacy_args.target_delta,
            non_private=privacy_args.non_private,
            accounting_mode=privacy_args.accounting_mode,
            clipping_mode=privacy_args.clipping_mode,
            clipping_fn=privacy_args.clipping_fn,
            clipping_style='layer-wise',
            num_GPUs=num_GPUs,
            torch_seed_is_fixed=True,
        )
    else:
        privacy_engine = PrivacyEngine_Distributed_Stage_2_and_3(
            module=model,
            batch_size=args.logical_batch_size,
            sample_size=total_train_data_length,
            epochs=effective_epochs,
            max_grad_norm=privacy_args.per_example_max_grad_norm,
            noise_multiplier=privacy_args.noise_multiplier,
            target_epsilon=privacy_args.target_epsilon,
            target_delta=privacy_args.target_delta,
            non_private=privacy_args.non_private,
            accounting_mode=privacy_args.accounting_mode,
            clipping_mode=privacy_args.clipping_mode,
            clipping_fn=privacy_args.clipping_fn,
            clipping_style='layer-wise',
            num_GPUs=num_GPUs,
            torch_seed_is_fixed=True,
        )

    privacy_args.noise_multiplier = privacy_engine.noise_multiplier
    privacy_args.target_delta = privacy_engine.target_delta

    # Create trainer (without latent variables)
    trainer = Trainer(
        model=model,
        model_pretrain=model_pretrain,
        tokenizer=tokenizer,
        args=training_args,
        privacy_args=privacy_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        lambda_kl=args.lambda_kl,
        dataset_name=args.dataset_name,
        kl_step=args.kl_step,
        alpha=args.alpha,
        min_lambda_kl=args.min_lambda_kl,
        max_lambda_kl=args.max_lambda_kl,
    )

    # Initialize the optimizer (only LLM parameters)
    params = model.parameters()

    optimizer = torch.optim.AdamW(
        params=params,
        lr=training_args.learning_rate,
        betas=(training_args.adam_beta1, training_args.adam_beta2),
        eps=training_args.adam_epsilon,
    )
    trainer.optimizer = optimizer

    print('\nPrivacy Configuration:')
    print(json.dumps(privacy_args.__dict__, indent=4))

    if not training_args.deepspeed_config:
        privacy_engine.attach(optimizer)

    print("Training...")
    if args.resume_from_checkpoint:
        print(f"Resuming training from checkpoint: {args.resume_from_checkpoint}")
        trainer.train(model_path=args.resume_from_checkpoint)
    else:
        trainer.train()

    print("Saving last checkpoint of the model")
    model.save_pretrained(os.path.join(args.output_dir, "final_checkpoint/"))


def main(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    train_dataset, eval_dataset, total_train_data_length = create_datasets(tokenizer, args)
    run_training(args, tokenizer, train_dataset, eval_dataset, total_train_data_length)


if __name__ == "__main__":
    args = get_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    logging.set_verbosity_error()

    main(args)
