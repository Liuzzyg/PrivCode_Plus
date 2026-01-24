"""
Unconditional Code Generation and Prompt Extraction

This script generates code snippets unconditionally (from scratch) and then
uses a local LLM to extract corresponding prompts from the generated code.

Workflow:
1. Load DP-trained model (no latent variables)
2. Generate code unconditionally with multi-language support
   - 90% Python
   - 10% Other languages (uniformly distributed among languages in Magicoder)
3. Use extractor LLM to extract prompts from generated code
4. Save (prompt, code) pairs as synthetic dataset

Key Difference from Latent Version:
- No latent encoder/decoder needed
- No prefix conditioning
- Pure unconditional generation from the fine-tuned LLM
"""

import json
import argparse
import os
import torch
import random

from tqdm import tqdm
from typing import List, Dict, Tuple
from vllm import LLM, SamplingParams


def load_jsonl(input_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def save_jsonl(output_path, data):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')


# ============================================================================
# Language Prefixes for Code Generation
# ============================================================================
# Based on Magicoder-OSS-Instruct-75K dataset language distribution
# Languages: Python, C++, Java, JavaScript, C, Go, Rust, TypeScript, PHP
#
# Training data format: ```language\n<code>\n```\n<explanation>
# We use "```language\ndef " or equivalent to encourage function definition
# ============================================================================

LANGUAGE_PREFIXES = {
    # Python - most common, function definition
    "python": "```python\n",

    # C++ - function definition
    "cpp": "```cpp\n",

    # Java - class with method
    "java": "```java\n",

    # JavaScript - function definition
    "javascript": "```javascript\n",

    # C - function definition
    "c": "```c\n",

    # Go - function definition
    "go": "```go\n",

    # Rust - function definition
    "rust": "```rust\n",

    # TypeScript - function definition
    "typescript": "```typescript\n",

    # PHP - function definition
    "php": "```php\n",
}

# Language identifiers for _extract_code
LANGUAGE_IDENTIFIERS = [
    'python', 'py', 'cpp', 'c++', 'c', 'java', 'javascript', 'js',
    'go', 'rust', 'typescript', 'ts', 'php'
]


def get_language_distribution(num_samples: int, python_ratio: float = 0.9) -> List[Tuple[str, int]]:
    """
    Calculate how many samples to generate for each language.

    Args:
        num_samples: Total number of samples to generate
        python_ratio: Ratio of Python samples (default 0.9 = 90%)

    Returns:
        List of (language, count) tuples
    """
    # Python gets 90%
    python_count = int(num_samples * python_ratio)

    # Other languages share the remaining 10% equally
    other_languages = [lang for lang in LANGUAGE_PREFIXES.keys() if lang != "python"]
    remaining = num_samples - python_count
    per_language = remaining // len(other_languages)
    extra = remaining % len(other_languages)

    distribution = [("python", python_count)]

    for i, lang in enumerate(other_languages):
        count = per_language + (1 if i < extra else 0)
        if count > 0:
            distribution.append((lang, count))

    return distribution


class UnconditionalCodeGenerator:
    """Generate code unconditionally using the DP-trained model."""

    def __init__(self, ckpt, use_transformers=False):
        """
        Initialize the unconditional code generator.

        Args:
            ckpt: Path to model checkpoint (merged checkpoint without latent modules)
            use_transformers: If True, use transformers library
                             If False, use vLLM (faster, recommended)
        """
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
                'temperature': 0.8,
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
                gpu_memory_utilization=0.8,
            )
            self.sampling_params = SamplingParams(
                max_tokens=2048,
                temperature=0.8,
                top_p=0.95
            )
            print(f"✓ Loaded model with vLLM")

    def generate_unconditional(self, batch_size=32, code_prefix="```python\ndef ", language="python"):
        """
        Generate code snippets unconditionally.

        Uses a code prefix to guide generation. The prefix should match
        the format seen during training.

        Args:
            batch_size: Number of samples to generate
            code_prefix: Prefix to start code generation.
            language: Language identifier for the generated code

        Returns:
            List of dictionaries with 'generated_code' and 'language' keys
        """
        if not self.use_transformers:
            # =====================================================
            # vLLM Generation (Faster, Recommended)
            # =====================================================
            prompts = [code_prefix for _ in range(batch_size)]
            outputs = self.llm.generate(prompts, self.sampling_params)

            results = []
            for output in outputs:
                generated_text = output.outputs[0].text
                code = self._extract_code(generated_text, code_prefix)

                results.append({
                    'generated_code': code,
                    'language': language,
                    'method': 'unconditional_vllm'
                })

            return results
        else:
            # =====================================================
            # Transformers Generation
            # =====================================================
            results = []

            input_ids = self.tokenizer(
                [code_prefix] * batch_size,
                return_tensors="pt"
            ).input_ids.to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(input_ids=input_ids, **self.gen_kwargs)

            for i in range(batch_size):
                generated_ids = outputs[i]
                generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                code = self._extract_code(generated_text, code_prefix)

                results.append({
                    'generated_code': code,
                    'language': language,
                    'method': 'unconditional_transformers'
                })

            return results

    def generate_multilingual(self, num_samples: int, batch_size: int = 128,
                              python_ratio: float = 0.9) -> List[Dict]:
        """
        Generate code samples with multi-language support.

        Args:
            num_samples: Total number of samples to generate
            batch_size: Batch size for generation
            python_ratio: Ratio of Python samples (default 0.9 = 90%)

        Returns:
            List of generated samples with language information
        """
        distribution = get_language_distribution(num_samples, python_ratio)

        print("\n[Language Distribution]")
        for lang, count in distribution:
            print(f"  {lang}: {count} samples ({100*count/num_samples:.1f}%)")
        print()

        all_results = []

        for language, count in distribution:
            if count == 0:
                continue

            prefix = LANGUAGE_PREFIXES.get(language, f"```{language}\n")
            print(f"Generating {count} {language} samples with prefix: {repr(prefix[:30])}...")

            num_batches = (count + batch_size - 1) // batch_size
            language_results = []

            for batch_idx in tqdm(range(num_batches), desc=f"Generating {language}"):
                current_batch_size = min(batch_size, count - len(language_results))
                batch_results = self.generate_unconditional(
                    current_batch_size,
                    code_prefix=prefix,
                    language=language
                )
                language_results.extend(batch_results)

            all_results.extend(language_results)
            print(f"✓ Generated {len(language_results)} {language} samples")

        # Shuffle the results to mix languages
        random.shuffle(all_results)

        return all_results

    def _extract_code(self, generated_text: str, prefix: str = "") -> str:
        """
        Extract code from generated text.

        The generated text typically has format:
        ```language
        <code>
        ```
        <explanation>

        We want to extract only the <code> part.
        """
        # Remove FIM (Fill-in-the-Middle) special tokens from Qwen2.5-Coder
        FIM_TOKENS = ['<|fim_prefix|>', '<|fim_suffix|>', '<|fim_middle|>', '<|fim_pad|>']
        code = generated_text
        for token in FIM_TOKENS:
            code = code.replace(token, '')

        # If there's a closing ```, extract the code before it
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

        # No closing ```, return the whole text (might be pure code)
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
            languages = ["python"] * len(codes)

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
    print("Unconditional Multi-Language Code Generation and Prompt Extraction")
    print("=" * 80)
    print(f"Python ratio: {args.python_ratio * 100:.0f}%")
    print(f"Other languages ratio: {(1 - args.python_ratio) * 100:.0f}% (uniformly distributed)")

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
                'language': sample.get('language', 'python')
            }
            for sample in all_generated
        ]
        print(f"Loaded {len(all_generated)} code snippets from existing file")
    else:
        # Step 1: Initialize code generator
        print("\n[Step 1] Initializing unconditional code generator...")
        generator = UnconditionalCodeGenerator(
            ckpt=args.ckpt,
            use_transformers=args.use_transformers
        )

        # Step 2: Generate code with multi-language support
        print(f"\n[Step 2] Generating {args.num_samples} code snippets...")

        all_generated = generator.generate_multilingual(
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            python_ratio=args.python_ratio
        )

        print(f"\nGenerated {len(all_generated)} code snippets total")

        # Print language statistics
        lang_counts = {}
        for sample in all_generated:
            lang = sample.get('language', 'unknown')
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

        print("\n[Generation Statistics]")
        for lang, count in sorted(lang_counts.items(), key=lambda x: -x[1]):
            print(f"  {lang}: {count} samples ({100*count/len(all_generated):.1f}%)")

        # Save intermediate results (code only)
        print("\n[Step 3] Saving intermediate code snippets...")
        code_only_results = [
            {
                'solution': sample['generated_code'],
                'language': sample.get('language', 'python')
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
        languages = [sample.get('language', 'python') for sample in all_generated]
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
                    'language': sample.get('language', 'python')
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
                'language': sample.get('language', 'python')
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
                        help="Path to checkpoint directory (merged checkpoint)")
    parser.add_argument("--save_path", type=str, required=True,
                        help="Path to save generated data")
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Number of samples to generate")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size for code generation")
    parser.add_argument("--use_transformers", action="store_true",
                        help="Use transformers instead of vLLM (slower but more flexible)")

    # Multi-language generation
    parser.add_argument("--python_ratio", type=float, default=0.9,
                        help="Ratio of Python samples (default 0.9 = 90%)")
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

    print("Checkpoint path:", args.ckpt)
    print("Save path:", args.save_path)
    print("Use transformers:", args.use_transformers)
    print("Python ratio:", args.python_ratio)

    main(args)
