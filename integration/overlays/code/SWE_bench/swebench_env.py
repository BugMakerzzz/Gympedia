"""
GEM-style environment wrapper for SWE-bench evaluation.
Minimal changes to existing run_evaluation.py logic.
"""

import json
import docker
from typing import Any, Tuple, Optional
from pathlib import Path

from swebench.harness.constants import (
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PREDICTION,
    RUN_EVALUATION_LOG_DIR,
    LOG_REPORT,
)
from swebench.harness.run_evaluation import run_instance
from swebench.harness.test_spec.test_spec import make_test_spec
from swebench.harness.utils import load_swebench_dataset
from swebench.inference.make_datasets.utils import extract_diff, extract_minimal_patch

from gem.core import Env


# SWE-bench official prompt templates (from create_instance.py)
PATCH_EXAMPLE = """--- a/file.py
+++ b/file.py
@@ -1,27 +1,35 @@
 def euclidean(a, b):
-    while b:
-        a, b = b, a % b
-    return a
+    if b == 0:
+        return a
+    return euclidean(b, a % b)


 def bresenham(x0, y0, x1, y1):
     points = []
     dx = abs(x1 - x0)
     dy = abs(y1 - y0)
-    sx = 1 if x0 < x1 else -1
-    sy = 1 if y0 < y1 else -1
-    err = dx - dy
+    x, y = x0, y0
+    sx = -1 if x0 > x1 else 1
+    sy = -1 if y0 > y1 else 1

-    while True:
-        points.append((x0, y0))
-        if x0 == x1 and y0 == y1:
-            break
-        e2 = 2 * err
-        if e2 > -dy:
+    if dx > dy:
+        err = dx / 2.0
+        while x != x1:
+            points.append((x, y))
             err -= dy
-            x0 += sx
-        if e2 < dx:
-            err += dx
-            y0 += sy
+            if err < 0:
+                y += sy
+                err += dx
+            x += sx
+    else:
+        err = dy / 2.0
+        while y != y1:
+            points.append((x, y))
+            err -= dx
+            if err < 0:
+                x += sx
+                err += dy
+            y += sy

+    points.append((x, y))
     return points"""


def make_code_text(files_dict, add_line_numbers=True):
    """Format code files with line numbers."""
    all_text = ""
    for filename, contents in sorted(files_dict.items()):
        all_text += f"[start of {filename}]\n"
        if add_line_numbers:
            for ix, line in enumerate(contents.split("\n"), start=1):
                all_text += f"{ix} {line}\n"
        else:
            all_text += contents + "\n"
        all_text += f"[end of {filename}]\n"
    return all_text.strip("\n")


def make_prompt_style_3(problem_statement, readmes, file_contents):
    """
    SWE-bench official prompt style-3 (default).
    Returns the formatted prompt text.
    """
    premise = "You will be provided with a partial code base and an issue statement explaining a problem to resolve."
    readmes_text = make_code_text(readmes) if readmes else ""
    code_text = make_code_text(file_contents) if file_contents else ""
    
    example_explanation = (
        "Here is an example of a patch file. It consists of changes to the code base. "
        "It specifies the file names, the line numbers of each change, and the removed and added lines. "
        "A single patch file can contain changes to multiple files."
    )
    final_instruction = (
        "I need you to solve the provided issue by generating a single patch file that I can apply "
        "directly to this repository using git apply. Please respond with a single patch "
        "file in the format shown above."
    )
    
    final_text = [
        premise,
        "<issue>",
        problem_statement,
        "</issue>",
        "",
        "<code>",
        readmes_text,
        code_text,
        "</code>",
        "",
        example_explanation,
        "<patch>",
        PATCH_EXAMPLE,
        "</patch>",
        "",
        final_instruction,
        "Respond below:",
    ]
    return "\n".join(final_text)


class SWEBenchEnv(Env):
    """
    GEM-style environment for SWE-bench evaluation.
    One instance = one episode.
    """
    
    def __init__(
        self,
        dataset_name: str = "SWE-bench/SWE-bench_Lite",
        split: str = "test",
        predictions_path: str = None,
        run_id: str = "gem-eval",
        timeout: int = 1800,
        rm_image: bool = False,
        force_rebuild: bool = False,
        namespace: str = "swebench",
        max_steps: int = 10,
    ):
        super().__init__()
        # 加载数据集和预测
        self.dataset_name = dataset_name
        self.split = split
        self.dataset = self._load_dataset(dataset_name, split)
        self.predictions = self._load_predictions(predictions_path)
        self.max_steps = max_steps
        # 配置
        self.run_id = run_id
        self.timeout = timeout
        self.rm_image = rm_image
        self.force_rebuild = force_rebuild
        self.namespace = namespace
        
        # Docker 客户端
        self.client = docker.from_env()
        
        # 状态
        self._steps = 0
        self.current_idx = 0
        self.current_instance = None
        self.current_test_spec = None

    def _check_bounds(self, idx: int) -> bool:
        """Return True if idx is within dataset bounds."""
        try:
            _ = self.dataset[idx]
            return True
        except (IndexError, TypeError):
            return False
        
    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict]:
        """
        加载下一个待评估的实例，返回包含 SWE-bench 标准 prompt 的 observation。
        Returns: (observation, info)
        observation: SWE-bench style-3 prompt 文本
        info: 包含 instance_id, test_spec, raw_instance 等
        """
        # 跳过已完成的实例（断点续跑逻辑）
        super().reset(seed=seed)
        self._steps = 0
        while self.current_idx < len(self.dataset):
            if not self._check_bounds(self.current_idx):
                break
            instance = self.dataset[self.current_idx]
            instance_id = instance[KEY_INSTANCE_ID]

            # 交互收集模式：每个实例只评估一次，跳过已评估过的
            report_file = (
                RUN_EVALUATION_LOG_DIR
                / self.run_id
                / "gem-model"
                / instance_id
                / LOG_REPORT
            )
            if report_file.exists():
                self.current_idx += 1
                continue
                
            # 找到待评估实例
            self.current_instance = instance
            self.current_test_spec = make_test_spec(
                instance,
                namespace=self.namespace,
            )

            observation = self._build_observation(instance)

            info = {
                "instance_id": instance_id,
                "test_spec": self.current_test_spec,
                "prediction": None,
                "raw_instance": instance,
            }
            
            self.current_idx += 1
            return observation, info
        
        # 所有实例评估完成
        return "ALL_DONE", {"completed": True}

    def _build_observation(self, instance: dict) -> str:
        """
        Build initial prompt using a priority order:
        1) text (preprocessed dataset)
        2) text_inputs (preprocessed dataset)
        3) official style-3 from readmes/file_contents
        4) simplified issue-only prompt
        """
        prompt_text = instance.get("text")
        if isinstance(prompt_text, str) and prompt_text.strip():
            return prompt_text

        prompt_text_inputs = instance.get("text_inputs")
        if isinstance(prompt_text_inputs, str) and prompt_text_inputs.strip():
            return prompt_text_inputs

        problem_statement = instance.get("problem_statement", "")
        readmes = instance.get("readmes", {})
        file_contents = instance.get("file_contents", {})
        if readmes or file_contents:
            return make_prompt_style_3(problem_statement, readmes, file_contents)
        return self._make_simple_prompt(problem_statement, instance)
    
    def _make_simple_prompt(self, problem_statement: str, instance: dict) -> str:
        """
        简化版 prompt（当数据集不包含 file_contents 时使用）。
        包含基本指令和问题描述，代码上下文需要模型通过其他方式获取。
        """
        repo = instance.get("repo", "unknown")
        base_commit = instance.get("base_commit", "")
        
        prompt_parts = [
            "You will be provided with a partial code base and an issue statement explaining a problem to resolve.",
            "",
            "<issue>",
            f"Repository: {repo}",
            f"Base Commit: {base_commit}",
            "",
            problem_statement,
            "</issue>",
            "",
            "<code>",
            "[Code context not included in dataset. You may need to explore the repository structure.]",
            "</code>",
            "",
            "I need you to solve the provided issue by generating a single patch file that I can apply "
            "directly to this repository using git apply. Please respond with a single patch "
            "file in the standard unified diff format.",
            "",
            "Example patch format:",
            "<patch>",
            PATCH_EXAMPLE,
            "</patch>",
            "",
            "Respond below with your patch:",
        ]
        return "\n".join(prompt_parts)
    
    def step(self, action: str) -> Tuple[str, float, bool, bool, dict]:
        """
        执行评估步骤。
        action: 模型生成的 patch（对应 run_instance 的核心逻辑）
        
        Returns: (observation, reward, terminated, truncated, info)
        """
        if self.current_instance is None:
            return "No instance to evaluate", 0.0, True, True, {"error": "Call reset() first"}
        self._steps += 1
        truncated = self._steps >= self.max_steps
        model_patch = extract_diff(action)
        if model_patch:
            model_patch = extract_minimal_patch(model_patch)
            model_patch = model_patch.strip()
        if not model_patch:
            observation = (
                "No valid patch found in your response. "
                "Please provide a unified diff patch wrapped in a <patch>...</patch> block."
            )
            if truncated:
                self.current_instance = None
                self.current_test_spec = None
            return (
                observation,
                0.0,
                False,
                truncated,
                {
                    "error": "empty_or_invalid_patch",
                    "instance_id": self.current_instance[KEY_INSTANCE_ID] if self.current_instance else None,
                    "step": self._steps,
                },
            )

        # 构造 prediction（复用原有数据结构）
        pred = {
            KEY_INSTANCE_ID: self.current_instance[KEY_INSTANCE_ID],
            KEY_MODEL: "gem-model",
            KEY_PREDICTION: model_patch,
        }

        # 调用原有的 run_instance 逻辑（复用核心评估流程）
        try:
            result = run_instance(
                test_spec=self.current_test_spec,
                pred=pred,
                rm_image=self.rm_image,
                force_rebuild=self.force_rebuild,
                client=self.client,
                run_id=self.run_id,
                timeout=self.timeout,
            )

            resolved = result.get("resolved", False)
            reward = 1.0 if resolved else 0.0
            terminated = resolved
            instance_id = self.current_instance[KEY_INSTANCE_ID]

            # 加载详细报告
            report_file = (
                RUN_EVALUATION_LOG_DIR
                / self.run_id
                / pred[KEY_MODEL].replace("/", "__")
                / instance_id
                / LOG_REPORT
            )

            info = {
                "instance_id": instance_id,
                "completed": result.get("completed", False),
                "resolved": resolved,
                "model_patch": model_patch,
                "step": self._steps,
            }

            if report_file.exists():
                report = json.loads(report_file.read_text())
                info["report"] = report
                instance_report = report.get(instance_id, {})
                tests_status = instance_report.get("tests_status", {})
                failed_tests = tests_status.get("FAIL_TO_PASS", {}).get("failure", [])
                if failed_tests and not resolved:
                    observation = (
                        f"Tests failed for {instance_id}. "
                        f"The following tests still fail: {', '.join(failed_tests[:10])}. "
                        f"Please revise your patch."
                    )
                else:
                    observation = (
                        f"Evaluation completed for {instance_id}. Resolved: {resolved}"
                    )
            else:
                # report.json 不存在通常意味着 patch apply 失败，从日志中提取错误
                log_file = report_file.parent / "run_instance.log"
                patch_error = ""
                if log_file.exists():
                    log_text = log_file.read_text(errors="replace")
                    error_lines = [
                        line for line in log_text.splitlines()
                        if "Patch Apply Failed" in line or "FAILED" in line or "malformed patch" in line
                    ]
                    if error_lines:
                        patch_error = " ".join(error_lines[:3])
                if patch_error:
                    observation = (
                        f"Patch apply failed for {instance_id}: {patch_error}. "
                        f"Please fix the patch format and try again."
                    )
                else:
                    observation = (
                        f"Evaluation completed for {instance_id}. Resolved: {resolved}"
                    )

        except Exception as e:
            observation = f"Error during evaluation: {str(e)}"
            reward = 0.0
            terminated = True
            truncated = True
            info = {"error": str(e), "instance_id": self.current_instance[KEY_INSTANCE_ID], "step": self._steps}

        if terminated or truncated:
            self.current_instance = None
            self.current_test_spec = None

        return observation, reward, terminated, truncated, info
    
    def close(self):
        """关闭 Docker 客户端"""
        if hasattr(self, 'client'):
            self.client.close()
    
    def _load_dataset(self, dataset_name, split):
        """加载 SWE-bench 数据集"""
        from pathlib import Path as _Path
        p = _Path(dataset_name)
        # Local parquet file — read directly to avoid HuggingFace Hub network calls
        if p.suffix == ".parquet" and p.exists():
            import pandas as pd
            df = pd.read_parquet(p)
            return df.to_dict(orient="records")
        # Local directory that looks like a HF dataset repo (data/*.parquet)
        if p.is_dir():
            parquet_files = sorted((p / "data").glob("*.parquet")) if (p / "data").exists() else sorted(p.glob("*.parquet"))
            if parquet_files:
                import pandas as pd
                df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
                return df.to_dict(orient="records")
        from swebench.harness.utils import load_swebench_dataset
        return load_swebench_dataset(dataset_name, split)
    
    def _load_predictions(self, predictions_path):
        """加载预测文件"""
        from swebench.harness.utils import get_predictions_from_file
        if predictions_path is None or not Path(predictions_path).exists():
            return {}  # 返回空 dict，表示没有预生成的 predictions
        predictions = get_predictions_from_file(
            predictions_path, self.dataset_name, self.split
        )
        return {p[KEY_INSTANCE_ID]: p for p in predictions}