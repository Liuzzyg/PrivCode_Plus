"""
External LLM Unconditional Code Generation and Prompt Extraction

This script generates code snippets with NO prefix using an external LLM
(e.g., meta-llama/Llama-3.1-70B-Instruct) without any DP fine-tuning,
then uses a local LLM to extract corresponding prompts from the generated code.

Key Difference from generate_uncond_0.py:
- Uses an external (non-DP-trained) LLM directly as the code generator
- No DP checkpoint or latent variables involved
- Tests whether a strong external expert model without domain fine-tuning
  can produce comparable synthetic data quality

Workflow:
1. Load external LLM (e.g., Llama-3.1-70B-Instruct)
2. Generate code with EMPTY prefix (no guidance)
3. Use extractor LLM to extract prompts from generated code
4. Save (prompt, code) pairs as synthetic dataset
"""

import json
import argparse
import os
import torch
import random

from tqdm import tqdm
from typing import List, Dict
from vllm import LLM, SamplingParams


def load_jsonl(input_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def save_jsonl(output_path, data):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')


# Language identifiers for _extract_code
LANGUAGE_IDENTIFIERS = [
    'python', 'py', 'cpp', 'c++', 'c', 'java', 'javascript', 'js',
    'go', 'rust', 'typescript', 'ts', 'php'
]


class ZeroPrefixCodeGenerator:
    """Generate code with NO prefix using an external LLM."""

    def __init__(self, args, ckpt, use_transformers=False):
        """
        Initialize the zero-prefix code generator.

        Args:
            args: Parsed command-line arguments
            ckpt: Path to external LLM (e.g., meta-llama/Llama-3.1-70B-Instruct)
            use_transformers: If True, use transformers library
                             If False, use vLLM (faster, recommended)
        """
        self.args = args
        self.use_transformers = use_transformers

        if self.use_transformers:
            # Use transformers for generation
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
                print(f"✓ Loaded model on GPU")
            else:
                print(f"✓ Loaded model on CPU")

            self.model.eval()

            # Generation config
            self.gen_kwargs = {
                'max_new_tokens': 512,
                'temperature': self.args.temperature,
                'top_p': 0.95,
                'do_sample': True,
                'pad_token_id': self.tokenizer.eos_token_id
            }
        else:
            # Use vLLM for faster generation (recommended)
            num_GPUs = torch.cuda.device_count()
            print(f"Loading model with vLLM (parallel num: {num_GPUs})...")

            self.llm = LLM(
                model=ckpt,
                tensor_parallel_size=num_GPUs,
                gpu_memory_utilization=0.9,
                max_model_len=8192,
            )
            self.sampling_params = SamplingParams(
                max_tokens=2048,
                temperature=self.args.temperature,
                top_p=0.8
            )
            print(f"✓ Loaded model with vLLM")

    def generate_zero_prefix(self, batch_size=32):
        """
        Generate code snippets with NO prefix (completely unconditional).

        Args:
            batch_size: Number of samples to generate

        Returns:
            List of dictionaries with 'generated_code' key
        """
        # Use empty string as prefix - truly unconditional generation
        empty_prefix = ""

        if not self.use_transformers:
            # =====================================================
            # vLLM Generation (Faster, Recommended)
            # =====================================================
            # Note: vLLM requires non-empty prompts, use BOS token or minimal prompt
            # We use a single space or BOS token as minimal "prompt"
            prompts = [empty_prefix for _ in range(batch_size)]

            # vLLM may not accept empty strings, so we use the tokenizer's bos token
            # or a minimal prompt. Let's try empty first, fallback to space
            try:
                outputs = self.llm.generate(prompts, self.sampling_params)
            except Exception as e:
                print(f"Empty prompt failed, trying with minimal prompt: {e}")
                prompts = [" " for _ in range(batch_size)]
                outputs = self.llm.generate(prompts, self.sampling_params)

            results = []
            for output in outputs:
                generated_text = output.outputs[0].text
                code = self._extract_code(generated_text)

                results.append({
                    'generated_code': code,
                    'language': self._detect_language(code),
                    'method': 'zero_prefix_external_vllm'
                })

            return results
        else:
            # =====================================================
            # Transformers Generation
            # =====================================================
            results = []

            # For transformers, we can use BOS token or empty tensor
            # Using BOS token if available
            if self.tokenizer.bos_token_id is not None:
                input_ids = torch.tensor([[self.tokenizer.bos_token_id]] * batch_size).to(self.model.device)
            else:
                # Fallback: use a minimal input
                input_ids = self.tokenizer(
                    [" "] * batch_size,
                    return_tensors="pt"
                ).input_ids.to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(input_ids=input_ids, **self.gen_kwargs)

            for i in range(batch_size):
                generated_ids = outputs[i]
                generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                code = self._extract_code(generated_text)

                results.append({
                    'generated_code': code,
                    'language': self._detect_language(code),
                    'method': 'zero_prefix_external_transformers'
                })

            return results

    def generate_all(self, num_samples: int, batch_size: int = 128) -> List[Dict]:
        """
        Generate all code samples with zero prefix.

        Args:
            num_samples: Total number of samples to generate
            batch_size: Batch size for generation

        Returns:
            List of generated samples
        """
        print(f"\n[Zero-Prefix External Generation]")
        print(f"  Total samples: {num_samples}")
        print(f"  Batch size: {batch_size}")
        print(f"  Prefix: NONE (empty string)")
        print()

        all_results = []
        num_batches = (num_samples + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(num_batches), desc="Generating (no prefix)"):
            current_batch_size = min(batch_size, num_samples - len(all_results))
            batch_results = self.generate_zero_prefix(current_batch_size)
            all_results.extend(batch_results)

        print(f"✓ Generated {len(all_results)} samples with zero prefix")

        # Print language statistics (auto-detected)
        lang_counts = {}
        for sample in all_results:
            lang = sample.get('language', 'unknown')
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

        print("\n[Auto-detected Language Statistics]")
        for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1]):
            print(f"  {lang}: {count} samples ({100*count/len(all_results):.1f}%)")

        return all_results

    def _detect_language(self, code: str) -> str:
        """
        Auto-detect programming language from code content.
        Simple heuristic-based detection.
        """
        code_lower = code.lower()

        # Check for language-specific patterns
        if 'def ' in code and ':' in code:
            return 'python'
        if '#include' in code:
            if 'iostream' in code or 'std::' in code:
                return 'cpp'
            return 'c'
        if 'public class' in code or 'public static void main' in code:
            return 'java'
        if 'function ' in code and ('{' in code or '=>' in code):
            if ': ' in code and ('string' in code_lower or 'number' in code_lower):
                return 'typescript'
            return 'javascript'
        if 'package main' in code or 'func ' in code:
            return 'go'
        if 'fn ' in code and '->' in code:
            return 'rust'
        if '<?php' in code or 'function ' in code and '$' in code:
            return 'php'

        # Default to unknown
        return 'unknown'

    def _extract_code(self, generated_text: str) -> str:
        """
        Extract code from generated text.

        The generated text might have various formats:
        - Pure code
        - ```language\n<code>\n```\n<explanation>
        - Natural language followed by code

        We try to extract the code part.
        """
        # Remove FIM (Fill-in-the-Middle) special tokens from Qwen2.5-Coder
        FIM_TOKENS = ['<|fim_prefix|>', '<|fim_suffix|>', '<|fim_middle|>', '<|fim_pad|>']
        code = generated_text
        for token in FIM_TOKENS:
            code = code.replace(token, '')

        # If there's a code block with ```, extract it
        if '```' in code:
            # Split by ``` and take content between first and second ```
            parts = code.split('```')
            if len(parts) >= 2:
                extracted = parts[0]  # Content before first ```
                # If code is empty, check the second part (after opening ```)
                if not extracted.strip():
                    # The text starts with ``` (e.g., "```python\n<code>")
                    # parts[1] would be "python\n<code>" or just "<code>"
                    extracted = parts[1]
                    # Remove language identifier if present
                    if '\n' in extracted:
                        lines = extracted.split('\n')
                        if lines[0].strip().lower() in LANGUAGE_IDENTIFIERS or lines[0].strip() == '':
                            extracted = '\n'.join(lines[1:])
                return extracted.strip()

        # No code block markers, return the whole text
        return code.strip()


class PromptExtractor:
    """Extract prompts from code using local LLM."""

    def __init__(self, model_name="meta-llama/Llama-3.1-70B-Instruct", tensor_parallel_size=1):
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
            gpu_memory_utilization=0.9,
            max_model_len=8192,
            trust_remote_code=True
        )

        self.sampling_params = SamplingParams(
            temperature=0.3,
            max_tokens=256,
            top_p=0.95
        )

        print(f"✓ LLM loaded for prompt extraction")

    def extract_prompts_batch(self, codes: List[str], languages: List[str] = None,
                               batch_size=10) -> List[str]:
        """
        Extract prompts for a batch of code snippets.

        Args:
            codes: List of code snippets
            languages: List of language identifiers (optional)
            batch_size: Number of codes to process at once

        Returns:
            List of extracted prompts
        """
        prompts = []

        if languages is None:
            languages = ["unknown"] * len(codes)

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
            batch_codes = codes[i:i + batch_size]
            batch_langs = languages[i:i + batch_size]

            # Create prompts for batch
            full_prompts = []
            for code, lang in zip(batch_codes, batch_langs):
                user_prompt = f"Code ({lang}):\n```{lang}\n{code}\n```\n\nProblem statement:"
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
    print("External LLM Unconditional Code Generation")
    print("=" * 80)
    print("Mode: NO PREFIX - completely unconditional generation via external LLM")

    # Check if code snippets already exist
    code_only_path = args.save_path.replace('.jsonl', '_code.jsonl')

    if os.path.exists(code_only_path) and not args.regenerate:
        print(f"\n✓ Found existing code snippets at {code_only_path}")
        print("Skipping code generation, loading existing codes...")

        with open(code_only_path, 'r', encoding='utf-8') as f:
            all_generated = [json.loads(line) for line in f]

        # Convert to expected format
        all_generated = [
            {
                'generated_code': sample['solution'],
                'language': sample.get('language', 'unknown')
            }
            for sample in all_generated
        ]
        print(f"Loaded {len(all_generated)} code snippets from existing file")
    else:
        # Step 1: Initialize code generator
        print("\n[Step 1] Initializing external LLM code generator...")
        generator = ZeroPrefixCodeGenerator(
            args=args,
            ckpt=args.ckpt,
            use_transformers=args.use_transformers
        )

        # Step 2: Generate code with NO prefix
        print(f"\n[Step 2] Generating {args.num_samples} code snippets (NO PREFIX)...")

        all_generated = generator.generate_all(
            num_samples=args.num_samples,
            batch_size=args.batch_size
        )

        print(f"\nGenerated {len(all_generated)} code snippets total")

        # Save intermediate results (code only)
        print("\n[Step 3] Saving intermediate code snippets...")
        code_only_results = [
            {
                'solution': sample['generated_code'],
                'language': sample.get('language', 'unknown')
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
        languages = [sample.get('language', 'unknown') for sample in all_generated]
        prompts = extractor.extract_prompts_batch(
            codes,
            languages=languages,
            batch_size=args.extractor_batch_size
        )

        # Combine prompts with codes
        final_results = []
        for sample, prompt in zip(all_generated, prompts):
            if prompt:  # Only keep if prompt extraction succeeded
                final_results.append({
                    'problem': prompt,
                    'solution': sample['generated_code'],
                    'language': sample.get('language', 'unknown')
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
                'language': sample.get('language', 'unknown')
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
                        help="Path to external LLM (e.g., meta-llama/Llama-3.1-70B-Instruct)")
    parser.add_argument("--save_path", type=str, required=True,
                        help="Path to save generated data")
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Number of samples to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Temperature for code generation")
    parser.add_argument("--batch_size", type=int, default=10,
                        help="Batch size for code generation")
    parser.add_argument("--use_transformers", action="store_true",
                        help="Use transformers instead of vLLM (slower but more flexible)")
    parser.add_argument("--regenerate", action="store_true",
                        help="Force regeneration even if code file exists")

    # Prompt extraction parameters
    parser.add_argument("--extractor_model", type=str, default=None,
                        help="LLM model for prompt extraction (e.g., meta-llama/Llama-3.1-70B-Instruct)")
    parser.add_argument("--extractor_tensor_parallel", type=int, default=1,
                        help="Number of GPUs for tensor parallelism in prompt extractor")
    parser.add_argument("--extractor_batch_size", type=int, default=10,
                        help="Batch size for prompt extraction")

    args = parser.parse_args()

    print("=" * 80)
    print("External LLM: Zero-Prefix Unconditional Generation")
    print("=" * 80)
    print("External model path:", args.ckpt)
    print("Save path:", args.save_path)
    print("Use transformers:", args.use_transformers)
    print("Prefix: NONE (empty string)")

    main(args)
