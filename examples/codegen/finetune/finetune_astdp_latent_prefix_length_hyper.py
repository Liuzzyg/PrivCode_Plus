import argparse
import os
import json
import torch
import pdb
import pandas as pd
from accelerate import Accelerator
from datasets import load_dataset, load_from_disk, Features, Value
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training , set_peft_model_state_dict
import torch.distributed
from torch.utils.data import IterableDataset
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainingArguments, logging, set_seed
# from transformers import Trainer, TrainingArguments
from transformers import TrainerCallback, TrainerState, TrainerControl
from transformers.optimization import get_linear_schedule_with_warmup
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from fastDP import PrivacyEngine, PrivacyEngine_Distributed_Stage_2_and_3

from trainer.trainer_deepspeed_astdp_latent_prefix_length_hyper import Trainer
from compiled_args import (PrivacyArguments, TrainingArguments)
from deepspeed.ops.adam import DeepSpeedCPUAdam


def get_args():
    parser = argparse.ArgumentParser()
    # parser.add_argument("--model_path", type=str, default="microsoft/Phi-3.5-mini-instruct")
    parser.add_argument("--model_path", type=str, default="deepseek-ai/deepseek-coder-1.3b-instruct")
    # parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    # parser.add_argument("--model_path", type=str, default="Qwen/CodeQwen1.5-7B")
    # parser.add_argument("--model_path", type=str, default="bigcode/starcoder2-3b")
    # parser.add_argument("--dataset_name", type=str, default="bigcode/starcoderdata")
    parser.add_argument("--dataset_name", type=str, default="ise-uiuc/Magicoder-OSS-Instruct-75K")
    # parser.add_argument("--dataset_name", type=str, default="HuggingFaceH4/CodeAlpaca_20K")
    # parser.add_argument("--dataset_name", type=str, default="data/starcoderdata_numpy_subset25k.jsonl")
    # parser.add_argument("--dataset_name", type=str, default="data/valid_processed_instruction_data_25k.jsonl")
    # parser.add_argument("--subset", type=str, default="python")
    parser.add_argument("--subset", type=str)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--size_valid_set", type=int, default=1000)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle_buffer", type=int, default=5000)

    # # # magicoder oss instruct data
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
    # parser.add_argument("--output_dir", type=str, default="examples/starcoder/finetune/checkpoints/starcoderdata_numpy/starcoder2-3b/dp1e-10")
    # parser.add_argument("--output_dir", type=str, default=".../checkpoints/valid_synthetic_numpy/deepseek-coder-1.3b-instruct/nodp_nolora_1norm")
    parser.add_argument("--output_dir", type=str, default=".../checkpoints/magicoder/deepseek-coder-1.3b-instruct/dp10_lbs512_temp")
    parser.add_argument("--log_freq", default=1, type=int)
    parser.add_argument("--eval_freq", default=1, type=int)
    parser.add_argument("--save_freq", default=5, type=int)
    parser.add_argument("--save_freq_epoch", default=1, type=int)

    parser.add_argument("--lambda_kl", type=float, default=None)
    parser.add_argument("--kl_step", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--min_lambda_kl", type=float, default=0.1)
    parser.add_argument("--max_lambda_kl", type=float, default=0.1)

    # Latent variable arguments
    parser.add_argument("--latent_dim", type=int, default=768, help="Dimension of latent variable z")
    parser.add_argument("--use_latent", type=str, default="no", help="Whether to use latent variable learning")
    parser.add_argument("--num_prefix_tokens", type=int, default=8, help="Number of virtual prefix tokens K in LatentConditionedDecoder")

    # DP
    parser.add_argument("--logical_batch_size", type=int, default=256)
    parser.add_argument("--per_example_max_grad_norm", type=float, default=1)
    parser.add_argument("--target_epsilon", type=float, default=10)
    parser.add_argument("--target_delta", type=float, default=1e-5)
    parser.add_argument("--non_private", type=str, default='no')
    # parser.add_argument("--non_private", type=str, default='y')
    parser.add_argument("--clipping_mode", type=str, default='ghost')

    # Resume from checkpoint
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume training from. If provided, will continue from that checkpoint's step.")

    return parser.parse_args()


def chars_token_ratio(dataset, tokenizer, input_column_name="prompt", output_column_name="completion", nb_examples=400): # alpaca, nb_examples=400):
    """
    Estimate the average number of characters per token in the dataset.
    """
    total_characters, total_tokens = 0, 0
    for _, example in tqdm(zip(range(nb_examples), iter(dataset)), total=nb_examples):
        text = prepare_sample_text(example, input_column_name, output_column_name)
        total_characters += len(text)
        if tokenizer.is_fast:
            total_tokens += len(tokenizer(text).tokens())
        else:
            total_tokens += len(tokenizer.tokenize(text))

    return total_characters / total_tokens


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param}"
    )

def prepare_sample_text(examples, input_column_name="prompt", output_column_name="completion"):
    """Prepare the text from a sample of the dataset."""
    texts = []
    for prompt, completion in zip(examples[input_column_name], examples[output_column_name]):
        # Simple concatenation with separator
        # Format: "<prompt><SEP><code>"
        # SEP is a special separator that will be used to split prompt and code
        text = f"{prompt}\n\n{completion}"
        texts.append(text)
    return texts


def prepare_sample_text_pii(examples):
    """Prepare the text from a sample of the dataset."""
    texts = []
    for text in examples['text']:
        # pdb.set_trace()
        texts.append(text)
    return texts


def create_datasets(tokenizer, args):
    if args.dataset_name == 'ise-uiuc/Magicoder-OSS-Instruct-75K':
        dataset = load_dataset(
            args.dataset_name,
            data_dir=args.subset,
            split=args.split,
            # use_auth_token=True,
            num_proc=args.num_workers if not args.streaming else None,
            streaming=args.streaming
        )
        # only train split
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
        # synthetic private api numpy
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

    elif args.dataset_name == '.../pii':
        dataset = load_dataset(
            args.dataset_name,
            split='test',
            # use_auth_token=True
        )
        # only train split
        dataset = dataset.train_test_split(train_size=0.99999, seed=args.seed)
        train_data = dataset['train']
        valid_data = dataset['test']
    # instance data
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
    # pdb.set_trace()

    def preprocess_function(examples):
        # For latent mode: separate prompt and code tokenization
        # For non-latent mode: use original concatenated format

        if args.use_latent == "yes":
            # ================================================================
            # LATENT MODE: Separately tokenize prompt and code
            # ================================================================
            # This ensures prompt and code are truly separated in the dataset
            # Prompt is ONLY used for encoder training, NOT for LLM training
            # ================================================================

            result = {
                "prompt_ids": [],
                "prompt_attention_mask": [],
                "code_ids": [],
                "code_labels": [],
                "code_attention_mask": []
            }

            pad_token_id = tokenizer.eos_token_id

            # Separately tokenize prompts and code
            prompts = [examples[args.input_column_name][i] for i in range(len(examples[args.input_column_name]))]
            completions = [examples[args.output_column_name][i] for i in range(len(examples[args.output_column_name]))]

            tokenized_prompts = tokenizer(prompts, truncation=False, padding=False, add_special_tokens=False)
            tokenized_code = tokenizer(completions, truncation=False, padding=False, add_special_tokens=False)

            for prompt_ids, code_ids in zip(tokenized_prompts["input_ids"], tokenized_code["input_ids"]):
                # Add EOS token to code
                code_ids = code_ids + [pad_token_id]

                # Create labels for code (all tokens participate in loss)
                code_labels = code_ids.copy()

                # Create attention masks
                prompt_mask = [1] * len(prompt_ids)
                code_mask = [1] * len(code_ids)

                # Split code into chunks (prompt doesn't need chunking, used as-is)
                for i in range(0, len(code_ids), args.seq_length):
                    code_chunk = code_ids[i : i + args.seq_length]
                    label_chunk = code_labels[i : i + args.seq_length]
                    mask_chunk = code_mask[i : i + args.seq_length]

                    # Handle padding for sequences shorter than args.seq_length
                    if len(code_chunk) < args.seq_length:
                        padding_length = args.seq_length - len(code_chunk)
                        code_chunk += [pad_token_id] * padding_length
                        label_chunk += [-100] * padding_length  # Padding tokens don't contribute to loss
                        mask_chunk += [0] * padding_length

                    # Store separately
                    result["prompt_ids"].append(prompt_ids)  # Original prompt (not chunked)
                    result["prompt_attention_mask"].append(prompt_mask)
                    result["code_ids"].append(code_chunk)
                    result["code_labels"].append(label_chunk)
                    result["code_attention_mask"].append(mask_chunk)

            return result

        else:
            # ================================================================
            # NON-LATENT MODE: Original concatenated format
            # ================================================================
            if args.dataset_name == '.../pii':
                buffer = prepare_sample_text_pii(examples)
            else:
                buffer = prepare_sample_text(examples, args.input_column_name, args.output_column_name)

            tokenized_data = tokenizer(buffer, truncation=False, padding=False, add_special_tokens=False)

            result = {
                "input_ids": [],
                "labels": [],
                "attention_mask": []
            }

            pad_token_id = tokenizer.eos_token_id
            separator_marker = tokenizer.encode("\n\n", add_special_tokens=False)

            for idx, (input_ids, original_text) in enumerate(zip(tokenized_data["input_ids"], buffer)):
                # Find separator position
                try:
                    separator_pos = None
                    for i in range(len(input_ids) - len(separator_marker) + 1):
                        if input_ids[i:i+len(separator_marker)] == separator_marker:
                            separator_pos = i + len(separator_marker)
                            break

                    if separator_pos is None:
                        prompt_end_idx = len(input_ids) // 2
                        print(f"Warning: No separator found in sample {idx}, using midpoint")
                    else:
                        prompt_end_idx = separator_pos
                except Exception as e:
                    prompt_end_idx = len(input_ids) // 2
                    print(f"Error finding separator in sample {idx}: {e}, using midpoint")

                # Generate labels (prompt tokens get -100)
                labels = [-100] * prompt_end_idx + input_ids[prompt_end_idx:]

                # Add EOS token
                input_ids.append(pad_token_id)
                labels.append(pad_token_id)

                # Create attention mask
                attention_mask = [1] * len(input_ids)

                # Split into chunks of args.seq_length
                for i in range(0, len(input_ids), args.seq_length):
                    seq = input_ids[i : i + args.seq_length]
                    lbl = labels[i : i + args.seq_length]
                    mask = attention_mask[i : i + args.seq_length]

                    # Handle padding for sequences shorter than args.seq_length
                    if len(seq) < args.seq_length:
                        padding_length = args.seq_length - len(seq)
                        seq += [pad_token_id] * padding_length
                        lbl += [-100] * padding_length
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
    # disable caching mechanism when using gradient checkpointing
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        # use_auth_token=True,
        # use_cache=not args.no_gradient_checkpointing,
        load_in_8bit=True,
        # device_map="auto",
        device_map={"": Accelerator().process_index},
        # device_map={'':torch.cuda.current_device()}
    )
    model_pretrain = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        # use_auth_token=True,
        # use_cache=not args.no_gradient_checkpointing,
        load_in_8bit=True,
        # device_map="auto",
        device_map={"": Accelerator().process_index},
        # device_map={'':torch.cuda.current_device()}
    )
    print(type(model))

    # Enable hidden states output for latent encoder training
    if args.use_latent == "yes":
        model.config.output_hidden_states = True
        model_pretrain.config.output_hidden_states = True
        print("✓ Enabled output_hidden_states for latent encoder training")

    model = prepare_model_for_kbit_training(model)
    model_pretrain = prepare_model_for_kbit_training(model_pretrain)

    print(type(model))
    # pdb.set_trace()
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # target_modules = ["c_proj", "c_attn", "q_attn"]  # starcoder
        target_modules = [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj"
        ]  # codeqwen  deepseek-coder  starcoder
        # target_modules = ["qkv_proj"]   # Phi-3.5-mini
    )

    model = get_peft_model(model, lora_config)
    model_pretrain = get_peft_model(model_pretrain, lora_config)

    print(type(model))

    print_trainable_parameters(model)

    train_data.start_iteration = 0
    # accelerator = Accelerator()
    num_GPUs = torch.cuda.device_count()
    print(f"Number of GPUs available: {torch.cuda.device_count()}")
    print(f"Number of GPUs available: {num_GPUs}")

    # train_data = accelerator.prepare(train_data)
    # val_data = accelerator.prepare(val_data)
    # model = accelerator.prepare(model)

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
        run_name="StarCoder-finetuned",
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
            # clipping_style=privacy_args.clipping_style,
            # origin_params=origin_params,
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
            # clipping_style=privacy_args.clipping_style,
            # origin_params=origin_params,
            num_GPUs=num_GPUs,
            torch_seed_is_fixed=True,
        )

    # Originally, these could have been null.
    privacy_args.noise_multiplier = privacy_engine.noise_multiplier
    privacy_args.target_delta = privacy_engine.target_delta

    # trainer = Trainer(model=model, args=training_args, train_dataset=train_data, eval_dataset=val_data, callbacks=[SavePeftModelCallback, LoadBestPeftModelCallback])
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
        latent_dim=args.latent_dim,
        use_latent=(args.use_latent.lower() in ['yes', 'y', 'true', '1']),
        num_prefix_tokens=args.num_prefix_tokens,
        )


    # ====================================================================
    # DP-SGD Protection Configuration
    # ====================================================================
    # IMPORTANT: Encoders are now registered as submodules of `model`
    # (see trainer initialization in trainer_deepspeed_astdp_latent.py)
    #
    # This means model.parameters() already includes ALL parameters:
    # - Base LLM (LoRA adapters)
    # - latent_encoder_code
    # - latent_encoder_prompt
    # - prefix_decoder
    #
    # We just need to get model.parameters() once - no need to add encoders separately!
    # ====================================================================

    print("\n" + "="*80)
    print("CONFIGURING DP-SGD PROTECTION")
    print("="*80)

    # Get ALL trainable parameters from model
    # (includes base model + encoders since they're registered as submodules)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # Count parameters by module for reporting
    llm_param_count = sum(p.numel() for n, p in model.named_parameters()
                          if p.requires_grad and not any(x in n for x in ['latent_encoder', 'prefix_decoder']))
    print(f"[1/4] LLM parameters:             {llm_param_count:>12,}")

    if args.use_latent.lower() in ['yes', 'y', 'true', '1']:
        code_param_count = sum(p.numel() for n, p in model.named_parameters()
                               if p.requires_grad and 'latent_encoder_code' in n)
        prompt_param_count = sum(p.numel() for n, p in model.named_parameters()
                                 if p.requires_grad and 'latent_encoder_prompt' in n)
        decoder_param_count = sum(p.numel() for n, p in model.named_parameters()
                                  if p.requires_grad and 'prefix_decoder' in n)

        print(f"[2/4] Code Encoder parameters:    {code_param_count:>12,}")
        print(f"[3/4] Prompt Encoder parameters:  {prompt_param_count:>12,}")
        print(f"[4/4] Prefix Decoder parameters:  {decoder_param_count:>12,}")

    total_param_count = sum(p.numel() for p in trainable_params)
    print("-" * 80)
    print(f"TOTAL parameters to protect:      {total_param_count:>12,}")
    print("="*80)

    # Initialize optimizer with ALL parameters (no duplicates!)
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=training_args.learning_rate,
        betas=(training_args.adam_beta1, training_args.adam_beta2),
        eps=training_args.adam_epsilon,
    )
    trainer.optimizer = optimizer

    print('\nPrivacy Configuration:')
    print(json.dumps(privacy_args.__dict__, indent=4))

    # ====================================================================
    # Attach DP-SGD to Optimizer
    # ====================================================================
    # NOTE: The privacy_engine was created with only `model` module
    # But our optimizer includes encoder parameters too
    #
    # The key insight: privacy_engine.attach() works at the optimizer level,
    # not module level. It will wrap ALL parameters in the optimizer,
    # including encoders!
    # ====================================================================
    if not training_args.deepspeed_config:
        print("\n[DP-SGD] Attaching privacy engine to optimizer...")
        privacy_engine.attach(optimizer)
        print("✅ DP-SGD attached successfully!")
        print(f"   - Clipping mode: {privacy_args.clipping_mode}")
        print(f"   - Max grad norm: {privacy_args.per_example_max_grad_norm}")
        print(f"   - Target epsilon: {privacy_args.target_epsilon}")
        print(f"   - Noise multiplier: {privacy_engine.noise_multiplier}")
        print("="*80 + "\n")
    else:
        print("\n⚠️  DeepSpeed mode: Privacy engine will be attached via DeepSpeed")
        print("="*80 + "\n")

    print("Training...")
    # Pass resume_from_checkpoint to trainer.train() if provided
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
