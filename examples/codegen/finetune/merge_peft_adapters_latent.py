"""
Merge LoRA adapters with base model and copy latent modules

This script extends the standard PEFT merging to also copy latent-related modules:
- latent_encoder_code.bin
- latent_encoder_prompt.bin
- prefix_decoder.bin

These modules are needed for latent-conditioned generation.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
import argparse
import json
import os
import shutil

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_name_or_path", type=str, required=True,
                        help="Path to base model (e.g., Qwen/Qwen2.5-Coder-1.5B)")
    parser.add_argument("--peft_model_path", type=str, required=True,
                        help="Path to PEFT checkpoint (e.g., .../checkpoint-100)")
    parser.add_argument("--save_merged_model_path", type=str, required=True,
                        help="Path to save merged model (e.g., .../checkpoint-100_merged)")
    parser.add_argument("--push_to_hub", action="store_true",
                        help="Push merged model to HuggingFace Hub")
    parser.add_argument("--copy_latent_modules", action="store_true", default=True,
                        help="Copy latent encoder and prefix decoder (default: True)")

    return parser.parse_args()

def copy_latent_modules(peft_model_path, save_merged_model_path):
    """
    Copy latent-related modules from PEFT checkpoint to merged model directory.

    Files to copy:
    - latent_encoder_code.bin
    - latent_encoder_prompt.bin
    - prefix_decoder.bin
    """
    latent_files = [
        "latent_encoder_code.bin",
        "latent_encoder_prompt.bin",
        "prefix_decoder.bin"
    ]

    copied_files = []
    missing_files = []

    for filename in latent_files:
        src_path = os.path.join(peft_model_path, filename)
        dst_path = os.path.join(save_merged_model_path, filename)

        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            file_size = os.path.getsize(dst_path) / (1024 * 1024)  # MB
            copied_files.append(f"{filename} ({file_size:.1f} MB)")
            print(f"✓ Copied {filename} ({file_size:.1f} MB)")
        else:
            missing_files.append(filename)
            print(f"⚠ Warning: {filename} not found in {peft_model_path}")

    if copied_files:
        print(f"\n✓ Copied {len(copied_files)} latent module(s):")
        for f in copied_files:
            print(f"  - {f}")

    if missing_files:
        print(f"\n⚠ Missing {len(missing_files)} file(s):")
        for f in missing_files:
            print(f"  - {f}")
        print("\nNote: If you're not using latent conditioning, this is expected.")

    return copied_files, missing_files

def main():
    args = get_args()

    print("="*80)
    print("Merging LoRA Adapters with Latent Module Support")
    print("="*80)
    print(f"Base model: {args.base_model_name_or_path}")
    print(f"PEFT model: {args.peft_model_path}")
    print(f"Output: {args.save_merged_model_path}")
    print(f"Copy latent modules: {args.copy_latent_modules}")
    print("="*80)

    # Step 1: Load base model
    print("\n[Step 1/5] Loading base model...")
    if args.base_model_name_or_path == "Qwen/CodeQwen1.5-7B":
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model_name_or_path,
            # cache_dir="/bigtemp/fzv6en/.cache/huggingface/hub",
            do_sample=True
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model_name_or_path,
            # cache_dir="/bigtemp/fzv6en/.cache/huggingface/hub",
        )
    print("✓ Base model loaded")

    # Step 2: Load PEFT adapter
    print("\n[Step 2/5] Loading PEFT adapter...")
    model = PeftModel.from_pretrained(base_model, args.peft_model_path)
    print("✓ PEFT adapter loaded")

    # Step 3: Merge and unload
    print("\n[Step 3/5] Merging adapter with base model...")
    model = model.merge_and_unload()
    print("✓ Adapter merged")

    # Step 4: Load tokenizer
    print("\n[Step 4/5] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name_or_path)
    print("✓ Tokenizer loaded")

    # Step 5: Save merged model and tokenizer
    print("\n[Step 5/5] Saving merged model...")
    if args.push_to_hub:
        print(f"Pushing to HuggingFace Hub...")
        model.push_to_hub(f"{args.base_model_name_or_path}-merged", use_temp_dir=False, private=True)
        tokenizer.push_to_hub(f"{args.base_model_name_or_path}-merged", use_temp_dir=False, private=True)
        print("✓ Pushed to hub")
    else:
        # Create output directory if it doesn't exist
        os.makedirs(args.save_merged_model_path, exist_ok=True)

        # Save model and tokenizer
        model.save_pretrained(args.save_merged_model_path)
        tokenizer.save_pretrained(args.save_merged_model_path)
        print(f"✓ Model saved to {args.save_merged_model_path}")

    # Step 6: Modify tokenizer_config.json to add "chat_template"
    print("\n[Step 6/5] Updating tokenizer config...")
    tokenizer_config_path = os.path.join(args.save_merged_model_path, "tokenizer_config.json")
    if os.path.exists(tokenizer_config_path):
        with open(tokenizer_config_path, "r+") as file:
            tokenizer_config = json.load(file)
            # Add the "chat_template" field
            tokenizer_config["chat_template"] = (
                "{{bos_token}}{{'You are an exceptionally intelligent coding assistant that consistently delivers "
                "accurate and reliable responses to user instructions.\n\n'}}\n"
                "{%- for message in messages %}\n"
                "    {%- if message['role'] == 'system' %}\n"
                "        {{ raise_exception('System messages are not allowed in this template.') }}\n"
                "    {%- else %}\n"
                "        {%- if message['role'] == 'user' %}\n"
                "{{'Question: ' + message['content'] + '\n\n'}}\n"
                "        {%- else %}\n"
                "{{'Answer: ' + message['content'] + eos_token + '\n\n'}}\n"
                "        {%- endif %}\n"
                "    {%- endif %}\n"
                "{%- endfor %}\n"
                "{{'Answer: '}}"
            )
            # Save the updated configuration
            file.seek(0)
            json.dump(tokenizer_config, file, indent=4)
            file.truncate()
        print("✓ Updated tokenizer_config.json with 'chat_template'")

    # Step 7: Copy latent modules
    if args.copy_latent_modules:
        print("\n[Step 7/5] Copying latent modules...")
        copied_files, missing_files = copy_latent_modules(args.peft_model_path, args.save_merged_model_path)

        if copied_files:
            print("\n✅ Latent modules copied successfully!")
        elif missing_files:
            print("\n⚠️  No latent modules found (this is OK if not using latent conditioning)")
    else:
        print("\n[Step 7/5] Skipping latent module copy (--copy_latent_modules=False)")

    print("\n" + "="*80)
    print("✅ Merging completed successfully!")
    print("="*80)
    print(f"\nMerged model saved to: {args.save_merged_model_path}")

    # Print summary
    print("\n📊 Summary:")
    print(f"  - Base model: {args.base_model_name_or_path}")
    print(f"  - PEFT adapter: {args.peft_model_path}")
    print(f"  - Merged model: {args.save_merged_model_path}")

    if args.copy_latent_modules:
        print(f"  - Latent modules: {len(copied_files)} copied, {len(missing_files)} missing")

    # Verify latent modules in output
    print("\n🔍 Verification:")
    output_files = os.listdir(args.save_merged_model_path)
    latent_files_in_output = [f for f in output_files if f.endswith('.bin') and 'latent' in f or 'prefix' in f]

    if latent_files_in_output:
        print("  ✓ Latent modules found in output directory:")
        for f in latent_files_in_output:
            print(f"    - {f}")
    else:
        print("  ⚠  No latent modules in output directory")
        print("    This is expected if you're not using latent conditioning")

    print("\n✨ Done!\n")

if __name__ == "__main__":
    main()
