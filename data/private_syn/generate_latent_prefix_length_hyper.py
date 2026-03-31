"""
Latent-Conditioned Code Generation and Prompt Extraction

This script generates code snippets from learned latent variables and then
uses a local LLM to extract corresponding prompts from the generated code.

Workflow:
1. Load DP-trained model with latent encoder
2. Sample latent variables z from learned prior or N(0, I)
3. Generate code conditioned on z
4. Use local LLM to extract prompts from generated code
5. Filter and validate the synthetic data
"""

import json
import argparse
import pdb
import os
import torch
import numpy as np

from tqdm import tqdm
from typing import Any, Dict, List
from datasets import load_dataset
from vllm import LLM, SamplingParams

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from examples.codegen.finetune.latent_encoder import LatentEncoder


def load_jsonl(input_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def save_jsonl(output_path, data):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')


class LatentCodeGenerator:
    """Generate code from latent variables using the trained model."""

    def __init__(self, args, ckpt, latent_dim, latent_encoder_path=None, prefix_decoder_path=None, use_transformers=False):
        """
        Initialize the code generator.

        Args:
            args: Parsed command-line arguments
            ckpt: Path to model checkpoint
            latent_dim: Dimension of latent variable
            latent_encoder_path: Path to latent encoder weights
            prefix_decoder_path: Path to prefix decoder weights
            use_transformers: If True, use transformers library (supports prefix conditioning)
                             If False, use vLLM (faster but no prefix support)
        """
        self.args = args
        self.latent_dim = latent_dim
        self.use_transformers = use_transformers or (prefix_decoder_path is not None)

        # Set device early for loading checkpoints
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if self.use_transformers:
            # Use transformers for generation (supports inputs_embeds)
            from transformers import AutoModelForCausalLM, AutoTokenizer
            print(f"Loading model with transformers from {ckpt}...")

            self.tokenizer = AutoTokenizer.from_pretrained(ckpt)

            # Load model on single GPU for prefix-based generation
            # Prefix embeddings and model must be on the same device
            self.model = AutoModelForCausalLM.from_pretrained(
                ckpt,
                torch_dtype=torch.float16,
                trust_remote_code=True
            )

            if torch.cuda.is_available():
                self.model = self.model.cuda()
                print(f"✓ Loaded model on single GPU (cuda:0)")
            else:
                print(f"✓ Loaded model on CPU")

            self.model.eval()

            # Get hidden size from model config
            self.hidden_size = self.model.config.hidden_size

            # Generation config
            self.gen_kwargs = {
                'max_new_tokens': 512,
                'temperature': self.args.temperature,
                'top_p': 0.95,
                'do_sample': True,
                'pad_token_id': self.tokenizer.eos_token_id
            }
        else:
            # Use vLLM for faster unconditional generation
            num_GPUs = torch.cuda.device_count()
            print(f"Loading model with vLLM (parallel num: {num_GPUs})...")

            self.llm = LLM(
                model=ckpt,
                tensor_parallel_size=num_GPUs,
                gpu_memory_utilization=0.8,
            )
            self.sampling_params = SamplingParams(
                max_tokens=2048,
                temperature=self.args.temperature,
                top_p=0.95
            )
            self.hidden_size = 1536  # Default
            print(f"✓ Loaded model with vLLM")

        # Load latent encoder if provided
        if latent_encoder_path and os.path.exists(latent_encoder_path):
            print(f"Loading latent encoder from {latent_encoder_path}")
            self.latent_encoder = LatentEncoder(
                input_dim=self.hidden_size,
                latent_dim=latent_dim,
                num_layers=2,
                use_vae=True
            )
            # Map to current device to handle device mismatch
            self.latent_encoder.load_state_dict(
                torch.load(latent_encoder_path, map_location=self.device)
            )
            self.latent_encoder.eval()
            self.latent_encoder = self.latent_encoder.to(self.device)
            print(f"✓ Loaded latent encoder")
        else:
            print("No latent encoder provided, will sample from N(0, I)")
            self.latent_encoder = None

        # Load prefix decoder if provided
        if prefix_decoder_path and os.path.exists(prefix_decoder_path):
            if not self.use_transformers:
                print("⚠️  Warning: Prefix decoder requires transformers library, switching to transformers mode")
                raise ValueError("Prefix decoder requires use_transformers=True or transformers-based initialization")

            print(f"Loading prefix decoder from {prefix_decoder_path}")
            from examples.codegen.finetune.latent_encoder import LatentConditionedDecoder
            self.prefix_decoder = LatentConditionedDecoder(
                latent_dim=latent_dim,
                hidden_dim=self.hidden_size,
                num_prompt_tokens=args.num_prefix_tokens
            )
            self.prefix_decoder.load_state_dict(torch.load(prefix_decoder_path))
            self.prefix_decoder.eval()
            self.prefix_decoder = self.prefix_decoder.cuda()
            print(f"✓ Loaded prefix decoder with {args.num_prefix_tokens} virtual tokens")
        else:
            print("No prefix decoder provided, will use unconditional generation")
            self.prefix_decoder = None

    def sample_latent_variables(self, batch_size, device='cuda'):
        """
        Sample latent variables z.

        If latent encoder is available, we could sample from learned prior.
        For simplicity, we sample from N(0, I).
        """
        return torch.randn(batch_size, self.latent_dim, device=device)

    def latent_to_prompt_prefix(self, z):
        """
        Convert latent variable to a prompt prefix for the LLM.

        Since vLLM doesn't support embedding-level input easily,
        we use a simple approach: encode z as a special token sequence.

        Alternative: Fine-tune the model to accept latent conditioning
        via a special embedding layer.
        """
        # For now, we generate unconditionally and rely on the learned distribution
        # In a full implementation, you would integrate latent conditioning into the model
        return "Question: "  # Simplified - the model should generate based on learned patterns

    def generate_from_latent(self, batch_size=32):
        """
        Generate code snippets from sampled latent variables.

        Three generation modes based on configuration:

        1. PREFIX-BASED (if prefix_decoder exists):
           - z ~ N(0,I) → prefix_decoder → prefix embeddings
           - LLM.generate(inputs_embeds=prefix) → code
           - Matches training: p(code | z)

        2. UNCONDITIONAL (vLLM, no prefix):
           - LLM.generate("```python\n") → code
           - Fallback mode

        3. UNCONDITIONAL (transformers, no prefix):
           - LLM.generate(bos_token) → code
           - Fallback mode

        Returns:
            List of dictionaries with 'latent' and 'generated_code' keys
        """
        # Sample latent variables z ~ N(0, I)
        z_batch = self.sample_latent_variables(batch_size)

        if self.prefix_decoder is not None and self.use_transformers:
            # =====================================================
            # MODE 1: PREFIX-BASED GENERATION (Recommended)
            # =====================================================
            print(f"Generating with prefix conditioning (z → prefix → code)...")
            results = []

            # Generate with larger batches for better GPU utilization
            gen_batch_size = batch_size
            num_batches = (batch_size + gen_batch_size - 1) // gen_batch_size

            for batch_idx in range(num_batches):
                start_idx = batch_idx * gen_batch_size
                end_idx = min(start_idx + gen_batch_size, batch_size)
                current_batch_size = end_idx - start_idx

                # Get z for this batch
                z_batch_current = z_batch[start_idx:end_idx]

                # Step 1: z → prefix embeddings
                with torch.no_grad():
                    prefix_embeds = self.prefix_decoder(z_batch_current)  # (batch, 8, hidden_dim)

                    # Convert to model's dtype (both on same device now)
                    prefix_embeds = prefix_embeds.to(dtype=self.model.dtype)

                    # Create attention mask for prefix tokens
                    batch_size_current = prefix_embeds.size(0)
                    num_prefix_tokens = prefix_embeds.size(1)
                    attention_mask = torch.ones(
                        batch_size_current, num_prefix_tokens,
                        dtype=torch.long,
                        device=prefix_embeds.device
                    )

                # Step 2: Generate from prefix embeddings
                outputs = self.model.generate(
                    inputs_embeds=prefix_embeds,
                    attention_mask=attention_mask,
                    **self.gen_kwargs
                )

                # Step 3: Decode generated tokens
                for i in range(current_batch_size):
                    generated_ids = outputs[i]
                    generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    code = self._extract_code(generated_text)

                    results.append({
                        'latent': z_batch[start_idx + i].cpu().numpy().tolist(),
                        'generated_code': code,
                        'method': 'prefix_conditioned'
                    })

            return results

        elif not self.use_transformers:
            # =====================================================
            # MODE 2: UNCONDITIONAL GENERATION (vLLM fallback)
            # =====================================================
            print(f"Generating unconditionally (vLLM mode, no prefix conditioning)...")
            prompts = ["```python\n" for _ in range(batch_size)]
            outputs = self.llm.generate(prompts, self.sampling_params)

            results = []
            for i, output in enumerate(outputs):
                generated_text = output.outputs[0].text
                code = self._extract_code(generated_text)

                results.append({
                    'latent': z_batch[i].cpu().numpy().tolist(),
                    'generated_code': code,
                    'method': 'unconditional_vllm'
                })

            return results

        else:
            # =====================================================
            # MODE 3: UNCONDITIONAL GENERATION (transformers, no prefix)
            # =====================================================
            print(f"Generating unconditionally (no prefix decoder)...")
            results = []
            gen_batch_size = batch_size
            num_batches = (batch_size + gen_batch_size - 1) // gen_batch_size

            for batch_idx in range(num_batches):
                start_idx = batch_idx * gen_batch_size
                end_idx = min(start_idx + gen_batch_size, batch_size)
                current_batch_size = end_idx - start_idx

                # Generate from BOS token
                input_ids = torch.tensor(
                    [[self.tokenizer.bos_token_id]] * current_batch_size,
                    device=self.model.device
                )

                outputs = self.model.generate(input_ids=input_ids, **self.gen_kwargs)

                for i in range(current_batch_size):
                    generated_ids = outputs[i]
                    generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    code = self._extract_code(generated_text)

                    results.append({
                        'latent': z_batch[start_idx + i].cpu().numpy().tolist(),
                        'generated_code': code,
                        'method': 'unconditional_transformers'
                    })

            return results

    def _extract_code(self, generated_text):
        """Extract code from generated text (remove markdown formatting if present)."""
        if '```' in generated_text:
            parts = generated_text.split('```')
            if len(parts) >= 2:
                code = parts[1].strip()
                # Remove language identifier (e.g., "python\n")
                if '\n' in code:
                    lines = code.split('\n')
                    if lines[0].strip() in ['python', 'py', 'cpp', 'c', 'java', 'javascript', 'js']:
                        code = '\n'.join(lines[1:])
                return code.strip()
        return generated_text.strip()


class PromptExtractor:
    """Extract prompts from code using local LLM."""

    def __init__(self, model_name="meta-llama/Llama-3.2-3B-Instruct", tensor_parallel_size=1):
        """
        Initialize the prompt extractor with a local LLM.

        Args:
            model_name: HuggingFace model name or local path
            tensor_parallel_size: Number of GPUs for tensor parallelism
        """
        print(f"Loading LLM for prompt extraction: {model_name}")

        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=0.9,  # High utilization since code generator is already released
            max_model_len=8192,
            trust_remote_code=True
        )

        self.sampling_params = SamplingParams(
            temperature=0.3,
            max_tokens=256,
            top_p=0.95
        )

        print(f"✓ LLM loaded for prompt extraction")

    def extract_prompt_from_code(self, code: str) -> str:
        """
        Extract a natural language prompt/problem statement from code.

        Args:
            code: The code snippet

        Returns:
            Extracted prompt string
        """
        system_prompt = """You are an expert programmer. Given a code snippet, extract or infer the most likely programming problem or task that this code is solving.

Your response should be:
1. A clear, concise problem statement
2. Written as if it's an instruction to a programmer
3. Focus on WHAT the code does, not HOW it does it

Example:
Code: def add(a, b): return a + b
Prompt: Write a function that adds two numbers and returns the result.

Respond with ONLY the problem statement, nothing else."""

        user_prompt = f"Code:\n```python\n{code}\n```\n\nProblem statement:"

        # Format for Llama chat template
        full_prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

        try:
            outputs = self.llm.generate([full_prompt], self.sampling_params)
            prompt = outputs[0].outputs[0].text.strip()
            return prompt

        except Exception as e:
            print(f"Error calling LLM: {e}")
            return ""

    def extract_prompts_batch(self, codes: List[str], batch_size=10) -> List[str]:
        """
        Extract prompts for a batch of code snippets.

        Args:
            codes: List of code snippets
            batch_size: Number of codes to process at once

        Returns:
            List of extracted prompts
        """
        prompts = []

        system_prompt = """You are an expert programmer. Given a code snippet, extract or infer the most likely programming problem or task that this code is solving.

Your response should be:
1. A clear, concise problem statement
2. Written as if it's an instruction to a programmer
3. Focus on WHAT the code does, not HOW it does it

Example:
Code: def add(a, b): return a + b
Prompt: Write a function that adds two numbers and returns the result.

Respond with ONLY the problem statement, nothing else."""

        # Process in batches for efficiency
        for i in tqdm(range(0, len(codes), batch_size), desc="Extracting prompts"):
            batch = codes[i:i + batch_size]

            # Create prompts for batch
            full_prompts = []
            for code in batch:
                user_prompt = f"Code:\n```python\n{code}\n```\n\nProblem statement:"
                full_prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                full_prompts.append(full_prompt)

            # Generate for batch
            outputs = self.llm.generate(full_prompts, self.sampling_params)

            # Extract texts
            for output in outputs:
                prompt = output.outputs[0].text.strip()
                prompts.append(prompt)

        return prompts


def main(args):
    print("=" * 80)
    print("Latent-Conditioned Code Generation and Prompt Extraction")
    print("=" * 80)

    # Check if code snippets already exist
    code_only_path = args.save_path.replace('.jsonl', '_code.jsonl')

    if os.path.exists(code_only_path):
        print(f"\n✓ Found existing code snippets at {code_only_path}")
        print("Skipping code generation, loading existing codes...")

        with open(code_only_path, 'r', encoding='utf-8') as f:
            all_generated = [json.loads(line) for line in f]

        # Convert to expected format
        all_generated = [
            {
                'generated_code': sample['solution'],
                'latent': sample.get('latent', [])
            }
            for sample in all_generated
        ]
        print(f"Loaded {len(all_generated)} code snippets from existing file")
    else:
        # Step 1: Initialize code generator
        print("\n[Step 1] Initializing code generator...")
        # Use the CODE encoder for generation (not the prompt encoder!)
        latent_encoder_path = os.path.join(args.ckpt, "latent_encoder_code.bin")
        prefix_decoder_path = os.path.join(args.ckpt, "prefix_decoder.bin")

        generator = LatentCodeGenerator(
            args=args,
            ckpt=args.ckpt,
            latent_dim=args.latent_dim,
            latent_encoder_path=latent_encoder_path if os.path.exists(latent_encoder_path) else None,
            prefix_decoder_path=prefix_decoder_path if os.path.exists(prefix_decoder_path) else None
        )

        # Step 2: Generate code from latent variables
        print(f"\n[Step 2] Generating {args.num_samples} code snippets from latent variables...")

        all_generated = []
        num_batches = (args.num_samples + args.batch_size - 1) // args.batch_size

        for batch_idx in tqdm(range(num_batches), desc="Generating code"):
            batch_size = min(args.batch_size, args.num_samples - len(all_generated))
            batch_results = generator.generate_from_latent(batch_size)
            all_generated.extend(batch_results)

        print(f"Generated {len(all_generated)} code snippets")

        # Save intermediate results (code only)
        print("\n[Step 3] Saving intermediate code snippets...")
        code_only_results = [
            {
                'solution': sample['generated_code'],
                # 'latent': sample['latent']
            }
            for sample in all_generated
        ]
        save_jsonl(code_only_path, code_only_results)
        print(f"✓ Saved {len(code_only_results)} code snippets to {code_only_path}")

        # Release GPU memory from code generator before loading prompt extractor
        print("\n[Step 4] Releasing code generator from GPU memory...")
        del generator
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("✓ GPU memory released")

    # Step 5: Extract prompts using local LLM
    print("\n[Step 5] Extracting prompts using local LLM...")

    if args.extractor_model:
        extractor = PromptExtractor(
            model_name=args.extractor_model,
            tensor_parallel_size=args.extractor_tensor_parallel
        )

        codes = [sample['generated_code'] for sample in all_generated]
        prompts = extractor.extract_prompts_batch(codes, batch_size=args.extractor_batch_size)

        # Combine prompts with codes
        final_results = []
        for sample, prompt in zip(all_generated, prompts):
            if prompt:  # Only keep if prompt extraction succeeded
                final_results.append({
                    'problem': prompt,
                    'solution': sample['generated_code'],
                    # 'latent': sample['latent']
                })

        print(f"Successfully extracted prompts: {len(final_results)} / {len(all_generated)}")

    else:
        print("Warning: No extractor model specified. Skipping prompt extraction.")
        print("Please set --extractor_model to extract prompts from generated code.")

        # Save without prompts for now
        final_results = [
            {
                'problem': '',  # Empty prompt
                'solution': sample['generated_code'],
                # 'latent': sample['latent']
            }
            for sample in all_generated
        ]

    # Step 6: Save final results
    print(f"\n[Step 6] Saving {len(final_results)} samples to {args.save_path}...")
    save_jsonl(args.save_path, final_results)

    print("\n" + "=" * 80)
    print("Generation complete!")
    print(f"Total samples generated: {len(all_generated)}")
    print(f"Final samples with prompts: {len(final_results)}")
    print(f"Code only saved to: {code_only_path}")
    print(f"Final data saved to: {args.save_path}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Path to checkpoint directory")
    parser.add_argument("--save_path", type=str, required=True,
                        help="Path to save generated data")
    parser.add_argument("--latent_dim", type=int, default=768,
                        help="Dimension of latent variable")
    parser.add_argument("--num_prefix_tokens", type=int, default=8,
                        help="Number of virtual prefix tokens K in LatentConditionedDecoder")
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Number of samples to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Temperature for code generation")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size for code generation")

    # Prompt extraction parameters
    parser.add_argument("--extractor_model", type=str, default=None,
                        help="LLM model for prompt extraction (e.g., meta-llama/Llama-3.2-3B-Instruct)")
    parser.add_argument("--extractor_tensor_parallel", type=int, default=1,
                        help="Number of GPUs for tensor parallelism in prompt extractor")
    parser.add_argument("--extractor_batch_size", type=int, default=10,
                        help="Batch size for prompt extraction")

    args = parser.parse_args()

    print("Checkpoint path:", args.ckpt)
    print("Save path:", args.save_path)
    print("Latent dimension:", args.latent_dim)

    main(args)
