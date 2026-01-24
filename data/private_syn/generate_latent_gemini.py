"""
Latent-Conditioned Code Generation and Prompt Extraction (Gemini API version)

This script generates code snippets from learned latent variables and then
uses Gemini API to extract corresponding prompts from the generated code.

Workflow:
1. Load DP-trained model with latent encoder
2. Sample latent variables z from learned prior or N(0, I)
3. Generate code conditioned on z
4. Use Gemini API to extract prompts from generated code
5. Filter and validate the synthetic data
"""

import json
import argparse
import pdb
import os
import torch
import numpy as np
import requests
import time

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

    def __init__(self, ckpt, latent_dim, latent_encoder_path=None, prefix_decoder_path=None, use_transformers=False):
        """
        Initialize the code generator.

        Args:
            ckpt: Path to model checkpoint
            latent_dim: Dimension of latent variable
            latent_encoder_path: Path to latent encoder weights
            prefix_decoder_path: Path to prefix decoder weights
            use_transformers: If True, use transformers library (supports prefix conditioning)
                             If False, use vLLM (faster but no prefix support)
        """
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
                print(f"✓ Loaded model on GPU")
            else:
                print(f"✓ Loaded model on CPU")

            self.model.eval()

            # Get hidden size from model config
            self.hidden_size = self.model.config.hidden_size

            # Generation config
            self.gen_kwargs = {
                'max_new_tokens': 512,
                'temperature': 0.8,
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
                temperature=0.8,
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
                num_prompt_tokens=8
            )
            self.prefix_decoder.load_state_dict(torch.load(prefix_decoder_path))
            self.prefix_decoder.eval()
            self.prefix_decoder = self.prefix_decoder.cuda()
            print(f"✓ Loaded prefix decoder with 8 virtual tokens")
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
            gen_batch_size = min(batch_size, 4)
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


class GeminiPromptExtractor:
    """Extract prompts from code using Gemini API."""

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        """
        Initialize the Gemini prompt extractor.

        Args:
            api_key: Gemini API key
            model: Gemini model name (default: gemini-2.0-flash)
        """
        self.api_key = api_key
        self.model = model
        self.api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

        print(f"✓ Using Gemini API for prompt extraction: {model}")

    def _call_gemini_api(self, prompt: str, max_retries: int = 3) -> str:
        """
        Call Gemini API with retry logic.

        Args:
            prompt: The prompt to send
            max_retries: Maximum number of retries

        Returns:
            Generated text from Gemini
        """
        headers = {
            "Content-Type": "application/json"
        }

        data = {
            "contents": [{
                "parts": [{
                    "text": prompt
                }]
            }],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 256,
                "topP": 0.95
            }
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.api_url}?key={self.api_key}",
                    headers=headers,
                    json=data,
                    timeout=30
                )

                if response.status_code == 200:
                    result = response.json()
                    if 'candidates' in result and len(result['candidates']) > 0:
                        text = result['candidates'][0]['content']['parts'][0]['text']
                        return text.strip()
                    else:
                        print(f"Warning: No candidates in Gemini response")
                        return ""
                else:
                    print(f"Gemini API error (attempt {attempt + 1}/{max_retries}): {response.status_code}")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)  # Exponential backoff
                    else:
                        print(f"Error response: {response.text}")
                        return ""

            except Exception as e:
                print(f"Error calling Gemini API (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    return ""

        return ""

    def extract_prompt_from_code(self, code: str) -> str:
        """
        Extract a natural language prompt/problem statement from code.

        Args:
            code: The code snippet

        Returns:
            Extracted prompt string
        """
        prompt = f"""You are an expert programmer. Given a code snippet, extract or infer the most likely programming problem or task that this code is solving.

Your response should be:
1. A clear, concise problem statement
2. Written as if it's an instruction to a programmer
3. Focus on WHAT the code does, not HOW it does it

Example:
Code: def add(a, b): return a + b
Prompt: Write a function that adds two numbers and returns the result.

Respond with ONLY the problem statement, nothing else.

Code:
```python
{code}
```

Problem statement:"""

        return self._call_gemini_api(prompt)

    def extract_prompts_batch(self, codes: List[str], batch_size: int = 1) -> List[str]:
        """
        Extract prompts for a batch of code snippets.
        Note: Gemini API processes one request at a time with rate limiting.

        Args:
            codes: List of code snippets
            batch_size: Ignored for Gemini API (processes sequentially)

        Returns:
            List of extracted prompts
        """
        prompts = []

        for code in tqdm(codes, desc="Extracting prompts with Gemini"):
            prompt = self.extract_prompt_from_code(code)
            prompts.append(prompt)

            # Rate limiting: small delay between requests
            time.sleep(0.1)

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
                'latent': sample['latent']
            }
            for sample in all_generated
        ]
        save_jsonl(code_only_path, code_only_results)
        print(f"✓ Saved {len(code_only_results)} code snippets to {code_only_path}")

        # Release GPU memory from code generator
        print("\n[Step 4] Releasing code generator from GPU memory...")
        del generator
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("✓ GPU memory released")

    # Step 5: Extract prompts using Gemini API
    print("\n[Step 5] Extracting prompts using Gemini API...")

    if args.gemini_api_key:
        extractor = GeminiPromptExtractor(
            api_key=args.gemini_api_key,
            model=args.gemini_model
        )

        codes = [sample['generated_code'] for sample in all_generated]
        prompts = extractor.extract_prompts_batch(codes)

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
        print("Warning: No Gemini API key provided. Skipping prompt extraction.")
        print("Please set --gemini_api_key to extract prompts from generated code.")

        # Save without prompts for now
        final_results = [
            {
                'problem': '',  # Empty prompt
                'solution': sample['generated_code'],
                'latent': sample['latent']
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
    parser.add_argument("--num_samples", type=int, default=10000,
                        help="Number of samples to generate")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for code generation")

    # Gemini API prompt extraction parameters
    parser.add_argument("--gemini_api_key", type=str, default=None,
                        help="Gemini API key for prompt extraction")
    parser.add_argument("--gemini_model", type=str, default="gemini-2.0-flash",
                        help="Gemini model to use (default: gemini-2.0-flash)")

    args = parser.parse_args()

    print("Checkpoint path:", args.ckpt)
    print("Save path:", args.save_path)
    print("Latent dimension:", args.latent_dim)

    main(args)
