"""
Prompt-Embedding Latent-Conditioned Code Generation and Prompt Extraction

This script generates code snippets from a prompt-embedding latent space and then
uses a local LLM to extract corresponding prompts from the generated code.

This is the PC-PreEmb / promptemb baseline variant, where:
  - The VAE encodes PROMPTS (not code snippets) into the latent space during training
  - At inference, z ~ N(0, I) is decoded into prefix embeddings via the prefix_decoder
  - Code is generated conditioned on those prefix embeddings
  - No code encoder, no contrastive alignment

Workflow:
1. Load DP-trained model with prompt latent encoder + prefix decoder
2. Sample latent variables z from N(0, I)
3. Decode z -> prefix embeddings via prefix_decoder
4. Generate code conditioned on prefix embeddings
5. Use local LLM to extract prompts from generated code
6. Filter and validate the synthetic data
"""

import json
import argparse
import os
import torch
import numpy as np

from tqdm import tqdm
from typing import Any, Dict, List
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


class PromptEmbCodeGenerator:
    """
    Generate code from prompt-space latent variables using the trained promptemb model.

    At inference, we sample z ~ N(0, I) and decode it into prefix embeddings via the
    DP-trained prefix_decoder. The junior model then generates code conditioned on
    these prefix embeddings. The prompt encoder (latent_encoder_prompt) is NOT used
    at inference time; only the prefix_decoder is needed.
    """

    def __init__(self, args, ckpt, latent_dim, prefix_decoder_path=None):
        """
        Args:
            args: Parsed command-line arguments
            ckpt: Path to merged model checkpoint
            latent_dim: Dimension of latent variable z
            prefix_decoder_path: Path to prefix decoder weights (.bin file)
        """
        self.args = args
        self.latent_dim = latent_dim

        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        # Prefix decoder requires transformers (not vLLM) because it injects
        # embedding-level inputs via inputs_embeds
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading model with transformers from {ckpt}...")

        self.tokenizer = AutoTokenizer.from_pretrained(ckpt)
        self.model = AutoModelForCausalLM.from_pretrained(
            ckpt,
            torch_dtype=torch.float16,
            trust_remote_code=True
        )

        if torch.cuda.is_available():
            self.model = self.model.cuda()
            print("✓ Loaded model on GPU (cuda:0)")
        else:
            print("✓ Loaded model on CPU")

        self.model.eval()
        self.hidden_size = self.model.config.hidden_size

        self.gen_kwargs = {
            'max_new_tokens': 512,
            'temperature': self.args.temperature,
            'top_p': 0.95,
            'do_sample': True,
            'pad_token_id': self.tokenizer.eos_token_id
        }

        # Load prefix decoder (required for latent-conditioned generation)
        if prefix_decoder_path and os.path.exists(prefix_decoder_path):
            print(f"Loading prefix decoder from {prefix_decoder_path}")
            from examples.codegen.finetune.latent_encoder import LatentConditionedDecoder
            self.prefix_decoder = LatentConditionedDecoder(
                latent_dim=latent_dim,
                hidden_dim=self.hidden_size,
                num_prompt_tokens=8
            )
            self.prefix_decoder.load_state_dict(
                torch.load(prefix_decoder_path, map_location=self.device)
            )
            self.prefix_decoder.eval()
            self.prefix_decoder = self.prefix_decoder.cuda()
            print("✓ Loaded prefix decoder with 8 virtual tokens")
        else:
            raise FileNotFoundError(
                f"prefix_decoder.bin not found at {prefix_decoder_path}. "
                "The promptemb generation requires a trained prefix decoder."
            )

    def sample_latent_variables(self, batch_size):
        """Sample z ~ N(0, I) from the standard normal prior."""
        return torch.randn(batch_size, self.latent_dim, device=self.device)

    def generate_from_latent(self, batch_size=32):
        """
        Generate code from sampled prompt-space latent variables.

        Generation mode: PREFIX-BASED
          z ~ N(0, I)  →  prefix_decoder  →  prefix embeddings
          LLM.generate(inputs_embeds=prefix_embeds)  →  code

        Returns:
            List of dicts with 'latent' and 'generated_code' keys.
        """
        z_batch = self.sample_latent_variables(batch_size)

        with torch.no_grad():
            prefix_embeds = self.prefix_decoder(z_batch)  # (batch, 8, hidden_dim)
            prefix_embeds = prefix_embeds.to(dtype=self.model.dtype)

            attention_mask = torch.ones(
                batch_size, prefix_embeds.size(1),
                dtype=torch.long,
                device=prefix_embeds.device
            )

        outputs = self.model.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=attention_mask,
            **self.gen_kwargs
        )

        results = []
        for i in range(batch_size):
            generated_ids = outputs[i]
            generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            code = self._extract_code(generated_text)

            results.append({
                'latent': z_batch[i].cpu().numpy().tolist(),
                'generated_code': code,
                'method': 'promptemb_prefix_conditioned'
            })

        return results

    def _extract_code(self, generated_text):
        """Extract code from generated text, stripping markdown fences if present."""
        if '```' in generated_text:
            parts = generated_text.split('```')
            if len(parts) >= 2:
                code = parts[1].strip()
                if '\n' in code:
                    lines = code.split('\n')
                    if lines[0].strip() in ['python', 'py', 'cpp', 'c', 'java', 'javascript', 'js']:
                        code = '\n'.join(lines[1:])
                return code.strip()
        return generated_text.strip()


class PromptExtractor:
    """Extract natural language prompts from code snippets using a local LLM."""

    def __init__(self, model_name="meta-llama/Llama-3.1-70B-Instruct", tensor_parallel_size=1):
        print(f"Loading LLM for prompt extraction: {model_name}")
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=0.9,
            max_model_len=8192,
            trust_remote_code=True
        )
        self.sampling_params = SamplingParams(
            temperature=0.3,
            max_tokens=256,
            top_p=0.95
        )
        print("✓ LLM loaded for prompt extraction")

    def extract_prompts_batch(self, codes: List[str], batch_size=10) -> List[str]:
        """
        Extract prompts for a batch of code snippets.

        Args:
            codes: List of code snippets
            batch_size: Number of codes to process at once

        Returns:
            List of extracted prompt strings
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

        for i in tqdm(range(0, len(codes), batch_size), desc="Extracting prompts"):
            batch = codes[i:i + batch_size]

            full_prompts = []
            for code in batch:
                user_prompt = f"Code:\n```python\n{code}\n```\n\nProblem statement:"
                full_prompt = (
                    f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                    f"{system_prompt}"
                    f"<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                    f"{user_prompt}"
                    f"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                )
                full_prompts.append(full_prompt)

            outputs = self.llm.generate(full_prompts, self.sampling_params)
            for output in outputs:
                prompts.append(output.outputs[0].text.strip())

        return prompts


def main(args):
    print("=" * 80)
    print("PromptEmb Latent-Conditioned Code Generation and Prompt Extraction")
    print("=" * 80)

    code_only_path = args.save_path.replace('.jsonl', '_code.jsonl')

    if os.path.exists(code_only_path):
        print(f"\n✓ Found existing code snippets at {code_only_path}")
        print("Skipping code generation, loading existing codes...")

        with open(code_only_path, 'r', encoding='utf-8') as f:
            all_generated = [json.loads(line) for line in f]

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
        print("\n[Step 1] Initializing promptemb code generator...")
        prefix_decoder_path = os.path.join(args.ckpt, "prefix_decoder.bin")

        generator = PromptEmbCodeGenerator(
            args=args,
            ckpt=args.ckpt,
            latent_dim=args.latent_dim,
            prefix_decoder_path=prefix_decoder_path
        )

        # Step 2: Generate code from latent variables
        print(f"\n[Step 2] Generating {args.num_samples} code snippets from prompt-space latent variables...")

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
            {'solution': sample['generated_code']}
            for sample in all_generated
        ]
        save_jsonl(code_only_path, code_only_results)
        print(f"✓ Saved {len(code_only_results)} code snippets to {code_only_path}")

        # Release GPU memory before loading the extractor LLM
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

        final_results = []
        for sample, prompt in zip(all_generated, prompts):
            if prompt:
                final_results.append({
                    'problem': prompt,
                    'solution': sample['generated_code'],
                })

        print(f"Successfully extracted prompts: {len(final_results)} / {len(all_generated)}")

    else:
        print("Warning: No extractor model specified. Skipping prompt extraction.")
        final_results = [
            {
                'problem': '',
                'solution': sample['generated_code'],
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
                        help="Path to merged checkpoint directory")
    parser.add_argument("--save_path", type=str, required=True,
                        help="Path to save generated data (.jsonl)")
    parser.add_argument("--latent_dim", type=int, default=768,
                        help="Dimension of the latent variable z (must match training)")
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Number of code snippets to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature for code generation")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size for code generation")

    # Prompt extraction
    parser.add_argument("--extractor_model", type=str, default=None,
                        help="HuggingFace model name for prompt extraction")
    parser.add_argument("--extractor_tensor_parallel", type=int, default=1,
                        help="Number of GPUs for tensor parallelism in the extractor")
    parser.add_argument("--extractor_batch_size", type=int, default=10,
                        help="Batch size for prompt extraction")

    args = parser.parse_args()

    print("Checkpoint path:", args.ckpt)
    print("Save path:", args.save_path)
    print("Latent dimension:", args.latent_dim)

    main(args)
