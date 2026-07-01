"""
GEM-style environment wrapper for KernelBench evaluation.
Wraps KernelBench's GPU kernel generation and evaluation into a standard RL-style interface.
"""

import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Optional, SupportsFloat, Tuple

import torch

from gem.core import Env


def _load_kernelbench_runtime() -> tuple[Any, Any, Any, Any, Any, Any]:
    """
    Load KernelBench modules with local-path fallbacks.

    This avoids import-time crashes when `kernelbench` is not installed as a
    site package but exists as a local source tree.
    """
    kb_src = Path(__file__).resolve().parent / "src"
    kb_src_str = str(kb_src)
    if not kb_src.exists():
        raise ModuleNotFoundError(
            "KernelBench local source not found. Expected directory: "
            f"`{kb_src}`"
        )
    if kb_src_str not in sys.path:
        sys.path.insert(0, kb_src_str)

    try:
        dataset_mod = importlib.import_module("kernelbench.dataset")
        eval_mod = importlib.import_module("kernelbench.eval")
        prompt_mod = importlib.import_module("kernelbench.prompt_constructor_toml")
        utils_mod = importlib.import_module("kernelbench.utils")
        checker_mod = importlib.import_module("kernelbench.kernel_static_checker")
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "KernelBench local import failed from "
            f"`{kb_src}`. Ensure it contains `kernelbench/` package."
        ) from e

    return (
        dataset_mod.construct_kernelbench_dataset,
        eval_mod.eval_kernel_against_ref,
        eval_mod.get_torch_dtype_from_string,
        prompt_mod.get_prompt_for_backend,
        utils_mod.extract_first_code,
        (utils_mod.set_gpu_arch, checker_mod.validate_kernel_static),
    )


class KernelBenchEnv(Env):
    """
    GEM-style environment for KernelBench evaluation.
    One instance = one episode (generate and evaluate a GPU kernel).

    Task: Generate efficient GPU kernels (CUDA/Triton/etc.) for PyTorch programs.
    Evaluation: Check correctness and measure speedup against PyTorch baseline.
    """

    def __init__(
        self,
        level: int = 1,
        dataset_src: str = "local",
        dataset_name: str = "ScalingIntelligence/KernelBench",
        dataset_base_path: str = None,
        backend: str = "cuda",
        precision: str = "fp32",
        gpu_arch: list = None,
        prompt_option: str = "one_shot",
        include_hardware_info: bool = False,
        hardware_gpu_name: str = None,
        num_correct_trials: int = 5,
        num_perf_trials: int = 100,
        timing_method: str = "cuda_event",
        timeout: int = 300,
        check_kernel: bool = False,
        eval_retry_attempts: int = 3,
        run_id: str = "gem-eval",
        log_dir: str = None,
        verbose: bool = False,
        seed: int = 0,
        **kwargs,
    ):
        """
        Initialize KernelBench environment.

        Args:
            level: KernelBench level (1=single kernels, 2=fusion, 3=full models)
            dataset_src: "huggingface" or "local"
            dataset_name: HuggingFace dataset name (used when dataset_src="huggingface")
            dataset_base_path: Local KernelBench dataset root (used when dataset_src="local")
            backend: "cuda", "triton", "hip", "cute", "tilelang", "thunderkittens"
            precision: "fp32", "fp16", "bf16"
            gpu_arch: List of GPU architectures, e.g., ["Ada"], ["Hopper"]
            prompt_option: "zero_shot", "one_shot", "few_shot"
            include_hardware_info: Include GPU hardware info in prompt
            hardware_gpu_name: GPU name for hardware-specific prompts
            num_correct_trials: Number of correctness check trials
            num_perf_trials: Number of performance measurement trials
            timing_method: "cuda_event" or other timing methods
            timeout: Timeout for evaluation in seconds
            check_kernel: Run static kernel validation (non-blocking, for diagnostics)
            eval_retry_attempts: Retries when eval returns None due to compile lock races
            run_id: Run identifier for logging
            log_dir: Directory for logs and results
            verbose: Enable verbose logging
            seed: Random seed
        """
        super().__init__()
        (
            self._construct_kernelbench_dataset,
            self._eval_kernel_against_ref,
            self._get_torch_dtype_from_string,
            self._get_prompt_for_backend,
            self._extract_first_code,
            kb_helpers,
        ) = _load_kernelbench_runtime()
        self._set_gpu_arch, self._validate_kernel_static = kb_helpers

        # Load dataset
        self.level = level
        self.dataset_src = dataset_src
        self.dataset_name = dataset_name
        self.dataset_base_path = (
            Path(dataset_base_path).expanduser().resolve()
            if dataset_base_path is not None
            else (Path(__file__).resolve().parent / "KernelBench").resolve()
        )

        dataset_kwargs = {
            "level": level,
            "source": dataset_src,
            "dataset_name": dataset_name,
        }
        if dataset_src == "local":
            dataset_kwargs["base_path"] = str(self.dataset_base_path)
            if not self.dataset_base_path.exists():
                raise FileNotFoundError(
                    f"KernelBench local dataset path not found: {self.dataset_base_path}"
                )

        self.dataset = self._construct_kernelbench_dataset(**dataset_kwargs)

        # Backend and precision configuration
        self.backend = backend.lower()
        self.precision = precision

        # GPU architecture
        # Keep arch unset by default so torch extensions target the local GPU.
        # Only force an arch list when the caller explicitly provides one.
        self.gpu_arch = gpu_arch
        if self.gpu_arch is not None:
            if not isinstance(self.gpu_arch, list):
                self.gpu_arch = [self.gpu_arch]
            self._set_gpu_arch(self.gpu_arch)

        # Prompt configuration
        self.prompt_option = prompt_option
        self.include_hardware_info = include_hardware_info
        self.hardware_gpu_name = hardware_gpu_name

        # Evaluation configuration
        self.num_correct_trials = num_correct_trials
        self.num_perf_trials = num_perf_trials
        self.timing_method = timing_method
        self.timeout = timeout
        self.check_kernel = check_kernel
        self.eval_retry_attempts = max(1, int(eval_retry_attempts))
        self.verbose = verbose

        # Logging
        self.run_id = run_id
        self.log_dir = Path(log_dir) if log_dir else Path("runs") / run_id
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Device
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # State
        self.seed = seed
        self.current_idx = 0
        self.current_problem: Optional[Any] = None
        self.current_prompt: Optional[str] = None
        self.problem_ids = self.dataset.get_problem_ids()

    def reset(self, seed: Optional[int] = None, **kwargs) -> Tuple[str, dict[str, Any]]:
        """
        Reset environment and load next problem.

        Args:
            seed: If provided, use as index to select specific problem

        Returns:
            observation: Prompt text for kernel generation
            info: Dictionary with problem metadata
        """
        super().reset(seed)

        # Use seed as problem index if provided, otherwise sequential
        if seed is not None:
            problem_idx = seed % len(self.dataset)
        else:
            problem_idx = self.current_idx
            self.current_idx = (self.current_idx + 1) % len(self.dataset)

        # Load problem
        problem_id = self.problem_ids[problem_idx]
        self.current_problem = self.dataset.get_problem_by_id(problem_id)

        # Build prompt
        self.current_prompt = self._build_prompt(self.current_problem)

        # Prepare info
        info = {
            "problem_id": self.current_problem.problem_id,
            "problem_name": self.current_problem.name,
            "level": self.current_problem.level,
            "backend": self.backend,
            "precision": self.precision,
            "reference_code": self.current_problem.code,
        }

        return self.current_prompt, info

    def _build_prompt(self, problem: Any) -> str:
        """
        Build prompt for kernel generation using KernelBench's prompt constructor.

        Args:
            problem: Problem object containing reference code

        Returns:
            Formatted prompt string
        """
        prompt = self._get_prompt_for_backend(
            ref_arch_src=problem.code,
            backend=self.backend,
            option=self.prompt_option,
            precision=self.precision,
            include_hardware=self.include_hardware_info,
            gpu_name=self.hardware_gpu_name,
        )
        return prompt

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        """
        Execute evaluation step with generated kernel code.

        Args:
            action: Generated kernel code (string)

        Returns:
            observation: Evaluation result message
            reward: KernelBench-aligned per-sample speed ratio (correct-only), else 0.0
            terminated: Always True (single-step episodes)
            truncated: True if evaluation failed/timed out
            info: Detailed evaluation results
        """
        if self.current_problem is None:
            return (
                "No problem loaded. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_problem_loaded"}
            )

        problem_id = self.current_problem.problem_id
        problem_name = self.current_problem.name

        # Extract code from model output
        kernel_code = self._extract_first_code(action, ["python", "cpp"])

        if kernel_code is None or not kernel_code.strip():
            self._log_result(problem_id, {
                "error": "empty_or_invalid_kernel",
                "raw_output": action[:500]  # Log first 500 chars
            })
            return (
                f"No valid kernel code found in output for problem {problem_id}.",
                0.0,
                True,
                True,
                {
                    "error": "empty_or_invalid_kernel",
                    "problem_id": problem_id,
                    "problem_name": problem_name,
                }
            )

        static_check_info = None
        # Optional: Static kernel validation (diagnostic only; non-blocking)
        if self.check_kernel:
            static_check_status, errors, warnings = self._validate_kernel_static(
                kernel_code,
                backend=self.backend,
                precision=self.precision,
            )
            static_check_info = {
                "passed": static_check_status,
                "errors": errors,
                "warnings": warnings,
            }
            if warnings and self.verbose:
                print(f"[WARN] Static check warnings for problem {problem_id}: {warnings}")

        # Evaluate kernel (retry if KernelBench eval signals lock-race via None)
        try:
            eval_result = None
            retry_count = 0
            while retry_count < self.eval_retry_attempts and eval_result is None:
                eval_result = self._evaluate_kernel_with_timeout(kernel_code)
                retry_count += 1

            if eval_result is None:
                info = {
                    "problem_id": problem_id,
                    "problem_name": problem_name,
                    "error": "eval_returned_none_after_retries",
                    "eval_retry_attempts": self.eval_retry_attempts,
                }
                if static_check_info is not None:
                    info["static_check"] = static_check_info
                self._log_result(problem_id, info, kernel_code)
                observation = (
                    f"Problem {problem_id} ({problem_name}): "
                    "Evaluation returned no result (likely compilation lock race) after retries."
                )
                reward = 0.0
                terminated = True
                truncated = True
                self.current_problem = None
                self.current_prompt = None
                return observation, reward, terminated, truncated, info

            # KernelBench-aligned per-sample speed ratio for correct samples.
            speedup = 0.0
            if eval_result.correctness and eval_result.ref_runtime > 0 and eval_result.runtime > 0:
                speedup = eval_result.ref_runtime / eval_result.runtime

            reward = speedup if eval_result.correctness else 0.0

            # Prepare detailed info
            info = {
                "problem_id": problem_id,
                "problem_name": problem_name,
                "compiled": eval_result.compiled,
                "correctness": eval_result.correctness,
                "runtime": eval_result.runtime,
                "ref_runtime": eval_result.ref_runtime,
                "speedup": speedup,
                "runtime_stats": eval_result.runtime_stats,
                "ref_runtime_stats": eval_result.ref_runtime_stats,
                "metadata": eval_result.metadata,
                "faster_than_ref": bool(eval_result.correctness and speedup > 1.0),
            }
            if static_check_info is not None:
                info["static_check"] = static_check_info

            # Log results
            self._log_result(problem_id, info, kernel_code)

            # Build observation message
            if eval_result.correctness:
                observation = (
                    f"Problem {problem_id} ({problem_name}): "
                    f"Correct! Speedup: {speedup:.2f}x "
                    f"(Kernel: {eval_result.runtime:.3f}ms, Baseline: {eval_result.ref_runtime:.3f}ms)"
                )
            elif eval_result.compiled:
                observation = (
                    f"Problem {problem_id} ({problem_name}): "
                    f"Compiled but incorrect. Check correctness."
                )
            else:
                observation = (
                    f"Problem {problem_id} ({problem_name}): "
                    f"Compilation failed."
                )

            terminated = True
            truncated = False

        except Exception as e:
            # Handle evaluation errors
            error_msg = str(e)
            info = {
                "problem_id": problem_id,
                "problem_name": problem_name,
                "error": "evaluation_exception",
                "error_message": error_msg,
            }
            self._log_result(problem_id, info)

            observation = f"Problem {problem_id} ({problem_name}): Evaluation error: {error_msg}"
            reward = 0.0
            terminated = True
            truncated = True

        # Clear current problem
        self.current_problem = None
        self.current_prompt = None

        return observation, reward, terminated, truncated, info

    def _evaluate_kernel_with_timeout(self, kernel_code: str):
        """Run KernelBench eval with optional timeout control."""
        eval_kwargs = {
            "original_model_src": self.current_problem.code,
            "custom_model_src": kernel_code,
            "measure_performance": True,
            "timing_method": self.timing_method,
            "verbose": self.verbose,
            "num_correct_trials": self.num_correct_trials,
            "num_perf_trials": self.num_perf_trials,
            "device": self.device,
            "backend": self.backend,
            "precision": self._get_torch_dtype_from_string(self.precision),
        }

        if self.timeout is None or self.timeout <= 0:
            return self._eval_kernel_against_ref(**eval_kwargs)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._eval_kernel_against_ref, **eval_kwargs)
            try:
                return future.result(timeout=self.timeout)
            except FuturesTimeoutError as e:
                raise TimeoutError(
                    f"KernelBench evaluation timed out after {self.timeout}s"
                ) from e

    def _log_result(self, problem_id: int, result: dict, kernel_code: str = None):
        """Log evaluation results to file."""
        log_file = self.log_dir / f"problem_{problem_id}_result.json"

        log_data = {
            "problem_id": problem_id,
            "level": self.level,
            "backend": self.backend,
            "precision": self.precision,
            "result": result,
        }

        if kernel_code:
            log_data["kernel_code"] = kernel_code

        with open(log_file, "w") as f:
            json.dump(log_data, f, indent=2)

    def get_state(self) -> dict[str, Any]:
        """Get current environment state."""
        return {
            "current_idx": self.current_idx,
            "current_problem_id": self.current_problem.problem_id if self.current_problem else None,
            "current_prompt": self.current_prompt,
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Set environment state."""
        self.current_idx = state.get("current_idx", 0)
        problem_id = state.get("current_problem_id")
        if problem_id is not None:
            self.current_problem = self.dataset.get_problem_by_id(problem_id)
        self.current_prompt = state.get("current_prompt")

    def __len__(self) -> int:
        """Return total number of problems in the dataset."""
        return len(self.dataset)
