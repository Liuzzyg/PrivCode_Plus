import json
import os
import tempfile
import subprocess
import shutil
import pdb
import resource
import signal
import sys
from tqdm import tqdm
from datasets import load_dataset
import argparse
import multiprocessing as mp


def detect_language_from_code(code_str):
    """
    Detect programming language from code snippet based on syntax patterns.

    Returns:
        str: Detected language ('python', 'java', 'cpp', 'typescript', 'swift', 'rust', 'php', 'shell', 'csharp') or 'unknown'
    """
    # First, check if the first line is a language identifier
    try:
        if not code_str.strip():
            return 'unknown'
        first_line = code_str.splitlines()[0].strip().lower()
    except IndexError:
        return 'unknown'

    valid_languages = {'python', 'typescript', 'swift', 'cpp', 'java', 'rust', 'php', 'shell', 'csharp'}
    if first_line in valid_languages:
        # Return the language directly if first line is a valid language identifier
        return first_line

    code_lower = code_str.lower().strip()

    # Python indicators
    python_indicators = [
        'def ', 'import ', 'from ', 'class ', 'print(',
        '__init__', 'self.', 'elif ', '# ', 'range(', 'len(',
        'lambda ', 'with ', 'as ', ': pass', 'self,'
    ]

    # Java indicators
    java_indicators = [
        'public class', 'private class', 'public static void main',
        'system.out.', 'public void', 'private void', 'extends ', 'implements ',
        'new ', '@override', 'import java.', 'package '
    ]

    # C++ indicators
    cpp_indicators = [
        '#include <', 'std::', 'cout <<', 'cin >>',
        'int main(', 'namespace ', 'vector<', 'using namespace',
        '#include "', 'iostream', 'nullptr'
    ]

    # TypeScript/JavaScript indicators
    typescript_indicators = [
        'function ', 'const ', 'let ', 'var ', '=>',
        'console.log', 'require(', 'export ', 'import ',
        'interface ', 'type ', ': string', ': number', 'async '
    ]

    # Swift indicators
    swift_indicators = [
        'func ', 'var ', 'let ', 'import foundation', 'import uikit',
        'override ', 'extension ', 'protocol ', 'struct ',
        'class ', ': int', ': string', 'guard ', 'if let '
    ]

    # Rust indicators
    rust_indicators = [
        'fn ', 'let mut ', 'pub fn', 'impl ', 'trait ',
        'use std::', 'println!(', 'vec![', 'match ', '-> ',
        '&str', 'option<', 'result<'
    ]

    # PHP indicators
    php_indicators = [
        '<?php', '$', 'echo ', 'function ', 'class ',
        'public function', 'private function', 'namespace ',
        '->',  'array(', 'foreach '
    ]

    # Shell indicators
    shell_indicators = [
        '#!/bin/bash', '#!/bin/sh', 'echo ', 'if [', 'fi',
        'then', 'else', 'elif', 'for ', 'while ', 'do',
        'done', 'esac', 'case ', '${'
    ]

    # C# indicators
    csharp_indicators = [
        'using system', 'namespace ', 'public class', 'private class',
        'public void', 'static void main', 'console.writeline',
        'public static', 'get; set;', 'override '
    ]

    # Count matches for each language
    scores = {
        'python': sum(1 for ind in python_indicators if ind in code_lower),
        'java': sum(1 for ind in java_indicators if ind in code_lower),
        'cpp': sum(1 for ind in cpp_indicators if ind in code_lower),
        'typescript': sum(1 for ind in typescript_indicators if ind in code_lower),
        'swift': sum(1 for ind in swift_indicators if ind in code_lower),
        'rust': sum(1 for ind in rust_indicators if ind in code_lower),
        'php': sum(1 for ind in php_indicators if ind in code_lower),
        'shell': sum(1 for ind in shell_indicators if ind in code_lower),
        'csharp': sum(1 for ind in csharp_indicators if ind in code_lower),
    }

    # Get language with highest score
    if max(scores.values()) == 0:
        return 'unknown'

    detected = max(scores, key=scores.get)
    return detected


def is_code_runnable(code_str, language, temp_dir):
    """
    Executes code for a specific language in a temporary directory.
    Supports: python, typescript, swift, cpp, java, rust, php, shell, csharp.
    """

    try:
        if not code_str.strip():
            return False
        first_line = code_str.splitlines()[0].strip().lower()
    except IndexError:
        return False
        
    valid_languages = {'python', 'typescript', 'swift', 'cpp', 'java', 'rust', 'php', 'shell', 'csharp'}
    if first_line in valid_languages:
        # Remove the invalid language header
        code_str = '\n'.join(code_str.splitlines()[1:]).strip()


    temp_dir = os.path.abspath(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)
    # pdb.set_trace()

    # Limit subprocess memory to 2 GB to catch runaway allocations
    MEM_LIMIT = 2 * 1024 * 1024 * 1024
    def _set_mem_limit():
        resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))

    try:
        if language.lower() == "python":
            # Run Python code
            result = subprocess.run(
                ["python", "-c", code_str],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "typescript":
            # Save code to a temporary .ts file and run with tsc + node
            temp_file = os.path.join(temp_dir, "temp.ts")
            with open(temp_file, "w") as f:
                f.write(code_str)
            subprocess.run(["tsc", temp_file], timeout=5, check=True,
                           preexec_fn=_set_mem_limit)
            result = subprocess.run(
                ["node", temp_file.replace(".ts", ".js")],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "swift":
            # Save code to a temporary .swift file and execute
            temp_file = os.path.join(temp_dir, "temp.swift")
            with open(temp_file, "w") as f:
                f.write(code_str)
            result = subprocess.run(
                ["swift", temp_file],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "cpp":
            # Save code to a temporary .cpp file and compile + run
            temp_file = os.path.join(temp_dir, "temp.cpp")
            binary_file = os.path.join(temp_dir, "temp")
            with open(temp_file, "w") as f:
                f.write(code_str)
            subprocess.run(["g++", temp_file, "-o", binary_file], timeout=5, check=True,
                           preexec_fn=_set_mem_limit)
            result = subprocess.run(
                [binary_file],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "java":
            # Save code to a temporary .java file and compile + run
            temp_file = os.path.join(temp_dir, "Temp.java")
            with open(temp_file, "w") as f:
                f.write(code_str)
            subprocess.run(["javac", temp_file], timeout=5, check=True,
                           preexec_fn=_set_mem_limit)
            result = subprocess.run(
                ["java", "-cp", temp_dir, "Temp"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "rust":
            # Save code to a temporary .rs file and compile + run
            temp_file = os.path.join(temp_dir, "temp.rs")
            binary_file = os.path.join(temp_dir, "temp")
            with open(temp_file, "w") as f:
                f.write(code_str)
            subprocess.run(["rustc", temp_file, "-o", binary_file], timeout=5, check=True,
                           preexec_fn=_set_mem_limit)
            result = subprocess.run(
                [binary_file],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "php":
            # Save code to a temporary .php file and execute
            temp_file = os.path.join(temp_dir, "temp.php")
            with open(temp_file, "w") as f:
                f.write(code_str)
            result = subprocess.run(
                ["php", temp_file],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "shell":
            # Save code to a temporary .sh file and execute
            temp_file = os.path.join(temp_dir, "temp.sh")
            with open(temp_file, "w") as f:
                f.write(code_str)
            result = subprocess.run(
                ["bash", temp_file],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                preexec_fn=_set_mem_limit,
            )
            return result.returncode == 0

        elif language.lower() == "csharp":
            # Save code to a temporary .cs file, compile, and execute with dotnet
            temp_file = os.path.join(temp_dir, "Program.cs")
            project_dir = os.path.join(temp_dir, "CSharpProject")
            os.makedirs(project_dir, exist_ok=True)
            with open(os.path.join(project_dir, "Program.cs"), "w") as f:
                f.write(code_str)
            subprocess.run(["dotnet", "new", "console", "-o", project_dir, "--force"],
                           timeout=10, check=True, preexec_fn=_set_mem_limit)
            subprocess.run(["dotnet", "run", "-p", project_dir],
                           timeout=10, check=True, preexec_fn=_set_mem_limit)
            return True

        else:
            # Unsupported language
            return False

    except Exception:
        return False
    finally:
        # Clean up temporary files
        try:
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)  # 删除整个临时目录及其内容
        except Exception as e:
            print(f"Error during cleanup: {e}")


def _runnable_worker(solution, language, temp_dir, q):
    """Runs is_code_runnable in an isolated process so OOM kills don't take down the worker."""
    # Mark this process as the preferred OOM kill target so the OOM killer
    # kills us before killing the parent worker process.
    try:
        with open('/proc/self/oom_score_adj', 'w') as f:
            f.write('1000')
    except Exception:
        pass
    result = is_code_runnable(solution, language, temp_dir)
    q.put(result)


def safe_is_code_runnable(solution, language, temp_dir, timeout=30):
    """
    Wraps is_code_runnable in a child process.
    If the child is OOM-killed (exitcode < 0), returns False and skips the sample.
    """
    q = mp.Queue()
    p = mp.Process(target=_runnable_worker, args=(solution, language, temp_dir, q))
    p.start()
    p.join(timeout=timeout)
    if p.is_alive():
        p.kill()
        p.join()
        print(f"[DEBUG] safe_is_code_runnable timeout, skipping sample")
        return False
    if p.exitcode != 0:
        print(f"[DEBUG] Child killed (exitcode={p.exitcode}), skipping sample")
        return False
    try:
        return q.get_nowait()
    except Exception:
        return False


def process_data_chunk(chunk, temp_dir, progress, result_queue):
    local_temp_dir = os.path.join(temp_dir, f"temp_{os.getpid()}")
    local_cleaned_data = []

    for data in chunk:
        try:
            # data is already a dict, no need to json.loads
            problem = data.get("problem", "")
            solution = data.get("solution", "")

            # Skip empty solutions
            if not solution or not solution.strip():
                print("[DEBUG] Skipping empty solution")
                continue

            # Detect language directly from code instead of mapping from prompt
            matched_language = detect_language_from_code(solution)
            print(f"[DEBUG] Detected language: {matched_language}")

            print(f"[DEBUG] Checking if code is runnable, language: {matched_language}")
            runnable = safe_is_code_runnable(solution, matched_language, local_temp_dir)
            print(f"[DEBUG] is_code_runnable returned: {runnable}")

            if runnable:
                local_cleaned_data.append(
                    {
                        "language": matched_language,
                        "problem": problem,
                        "solution": f"'''{solution}'''",
                    }
                )
                print(f"[DEBUG] Added to cleaned data! Total: {len(local_cleaned_data)}")
        except Exception as e:
            print(f"[DEBUG] Error processing sample: {e}")
            continue
        finally:
            # Update progress even if there's an error
            with progress.get_lock():
                progress.value += 1

    # Send results back via queue (no Manager needed)
    result_queue.put(local_cleaned_data)


def clean_data_with_executability_parallel(
    input_file, output_file, num_workers=4
):
    temp_dir = os.path.join(os.path.dirname(output_file), "temp")
    os.makedirs(temp_dir, exist_ok=True)

    with open(input_file, "r", encoding="utf-8") as infile:
        lines = [json.loads(line) for line in infile]

    total_lines = len(lines)
    chunk_size = (total_lines + num_workers - 1) // num_workers
    chunks = [
        lines[i : i + chunk_size] for i in range(0, total_lines, chunk_size)
    ]

    # Shared objects
    progress = mp.Value("i", 0)  # Shared progress counter
    result_queue = mp.Queue()    # Queue for collecting results (no Manager needed)

    # Create processes
    processes = []
    for chunk in chunks:
        p = mp.Process(
            target=process_data_chunk,
            args=(chunk, temp_dir, progress, result_queue),
        )
        processes.append(p)

    # Start progress bar; drain queue in loop to avoid pipe buffer deadlock
    flattened_data = []
    with tqdm(total=total_lines, desc="Processing data") as pbar:
        for p in processes:
            p.start()

        while any(p.is_alive() for p in processes):
            with progress.get_lock():
                pbar.update(progress.value - pbar.n)
            # Drain queue so workers don't block on full pipe buffer
            while not result_queue.empty():
                try:
                    flattened_data.extend(result_queue.get_nowait())
                except Exception:
                    break

        for p in processes:
            p.join()

    # Collect any remaining results after all processes finish
    while not result_queue.empty():
        flattened_data.extend(result_queue.get())
    print(f"[DEBUG] Total cleaned data entries: {len(flattened_data)}")

    with open(output_file, "w", encoding="utf-8") as outfile:
        for entry in flattened_data:
            outfile.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"Data cleaning completed. Cleaned data saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="Qwen/Qwen2.5-Coder-1.5B")
    parser.add_argument("--output_file", type=str, default="Qwen/Qwen2.5-Coder-1.5B")
    args = parser.parse_args()

    clean_data_with_executability_parallel(args.input_file, args.output_file, num_workers=4)
