"""
DeepResearchBench Environment for GEM.

Wraps the deepresearch_bench evaluation logic into a standard GEM environment interface.
This environment evaluates LLM-generated research reports against reference articles
using four dimensions: Comprehensiveness, Insight, Instruction Following, Readability.
"""

import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, SupportsFloat, Tuple

# Store original sys.path to restore later if needed
_ORIGINAL_SYS_PATH = sys.path.copy()

# Add deep_research_bench to path BEFORE any other imports
_DEEPRESEARCH_DIR = Path(__file__).parent
_DR_BENCH_DIR = _DEEPRESEARCH_DIR / "deep_research_bench"

# Must add these paths before importing from deep_research_bench
sys.path.insert(0, str(_DR_BENCH_DIR))  # For accessing prompt/ and utils/

from gem.core import Env
from gem.tools.search_tool import SearchTool
from gem.tools.web_browse_tool import WebBrowseTool
from gem.utils.model import Model, API_MODEL_MAP_DICT

# Import DRB components using the adjusted sys.path
from utils.clean_article import ArticleCleaner
from utils.io_utils import load_jsonl
from utils.json_extractor import extract_json_from_markdown
from utils.score_calculator import calculate_weighted_scores
from prompt.score_prompt_en import generate_merged_score_prompt as en_score_prompt
from prompt.score_prompt_zh import generate_merged_score_prompt as zh_score_prompt


class ModelAdapter:
    """Adapter to make gem.utils.model.Model compatible with DRB's expected interface."""
    
    def __init__(self, model_name: str, temperature: float = 0.0, max_tokens: int = 8192, seed: int = 42):
        """Initialize Model with a SimpleNamespace config."""
        self.config = SimpleNamespace(
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed
        )
        self.model = Model(self.config)
        self._default_max_tokens = max_tokens
    
    def generate(
        self, 
        user_prompt: str, 
        system_prompt: str = "",
        return_metadata: bool = False,
        stage: Optional[str] = None
    ) -> Any:
        """Generate text from prompt. Matches AIClient interface.
        
        Args:
            user_prompt: The user prompt
            system_prompt: Optional system prompt
            return_metadata: If True, return (content, stop_reason) tuple
            stage: Optional stage hint ('clean', 'score', 'fact') - affects max_tokens
        
        Returns:
            str or Tuple[str, str] depending on return_metadata
        """
        # Adjust max_tokens based on stage
        max_tokens = self._default_max_tokens
        if stage == "clean":
            max_tokens = 64000  # Cleaning may need more tokens
        elif stage == "score":
            max_tokens = 8192   # Scoring needs moderate tokens
        
        # Update config for this call
        original_max_tokens = self.model.config.max_tokens
        self.model.config.max_tokens = max_tokens
        
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            
            content = self.model.generate(messages)
            
            # Model class doesn't expose stop reason, assume "stop"
            # If content is empty or very short, might be an issue
            stop_reason = "stop" if content else "length"
            
            if return_metadata:
                return content, stop_reason
            return content
        finally:
            # Restore original max_tokens
            self.model.config.max_tokens = original_max_tokens


class DeepResearchBenchEnv(Env):
    """DeepResearchBench environment for evaluating research article quality.

    This environment loads research tasks and reference articles, then evaluates
    LLM-generated research reports across four dimensions:
    - Comprehensiveness: Breadth and depth of information coverage
    - Insight: Depth of analysis and originality
    - Instruction Following: Adherence to task requirements
    - Readability: Clarity and organization

    The evaluation uses a relative scoring system where the target article is
    compared against a reference article.
    """

    def __init__(
        self,
        data_dir: str = "/data/ljc/code/Gympedia/gem/envs/deepresearch/deep_research_bench",
        query_file: str = "data/prompt_data/query.jsonl",
        criteria_file: str = "data/criteria_data/criteria.jsonl",
        reference_file: str = "data/test_data/cleaned_data/reference.jsonl",
        raw_data_dir: str = "data/test_data/raw_data",
        cleaned_data_dir: str = "data/test_data/cleaned_data",
        max_steps: int = 1,
        language: str = "en",
        max_retries: int = 10,
        score_model_name: Optional[str] = None,
        clean_model_name: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        """Initialize the DeepResearchBench environment.

        Args:
            data_dir: Root directory for DRB data
            query_file: Path to query JSONL file with tasks
            criteria_file: Path to criteria JSONL file
            reference_file: Path to reference articles JSONL
            raw_data_dir: Directory for raw model outputs
            cleaned_data_dir: Directory for cleaned articles
            max_steps: Maximum steps per episode (typically 1 for eval)
            language: Language code ('en' or 'zh')
            max_retries: Max retries for LLM scoring
            score_model_name: Model name for scoring (defaults to api.Model)
            clean_model_name: Model name for article cleaning
            seed: Random seed
        """
        super().__init__()
        self.data_dir = Path(data_dir)
        self.query_file = self.data_dir / query_file
        self.criteria_file = self.data_dir / criteria_file
        self.reference_file = self.data_dir / reference_file
        self.raw_data_dir = self.data_dir / raw_data_dir
        self.cleaned_data_dir = self.data_dir / cleaned_data_dir
        self.max_steps = max_steps
        self.language = language
        self.max_retries = max_retries
        self.score_model_name = score_model_name
        self.clean_model_name = clean_model_name
        self.seed = seed

        # Initialize RNG
        self._rng = random.Random(seed)
        self._cursor = 0

        # Episode state
        self._episode_steps = 0
        self._done = False
        self._current_idx = -1
        self._current_task: Optional[Dict[str, Any]] = None
        self._current_criteria: Optional[Dict[str, Any]] = None
        self._current_reference: Optional[Dict[str, Any]] = None

        # Load dataset
        self.dataset = self._load_dataset()
        self.num_examples = len(self.dataset)
        if self.num_examples == 0:
            raise ValueError("DeepResearchBench dataset is empty.")

        # Initialize LLM clients
        self._init_llm_clients()

        # Load criteria and reference data into memory
        self._criteria_map = self._load_criteria()
        self._reference_map = self._load_references()

    def _init_llm_clients(self) -> None:
        """Initialize LLM clients for scoring and cleaning using gem.utils.model.Model."""
        # Use ModelAdapter to wrap gem.utils.model.Model with AIClient-like interface
        self.llm_client = ModelAdapter(
            model_name=self.score_model_name,
            temperature=0.0,
            max_tokens=8192,
            seed=self.seed or 42
        )
        self.clean_agent = ModelAdapter(
            model_name=self.clean_model_name,
            temperature=0.0,
            max_tokens=4096,
            seed=self.seed or 42
        )

        # Choose appropriate prompt template
        if self.language == "zh":
            self.score_prompt_template = zh_score_prompt
        else:
            self.score_prompt_template = en_score_prompt

    def _load_dataset(self) -> List[Dict[str, Any]]:
        """Load evaluation tasks from query file."""
        if not self.query_file.exists():
            raise FileNotFoundError(f"Query file not found: {self.query_file}")

        tasks = load_jsonl(str(self.query_file))

        # Filter by language
        tasks = [
            t for t in tasks
            if t.get("language", "en") == self.language
        ]

        return tasks

    def _load_criteria(self) -> Dict[str, Dict[str, Any]]:
        """Load criteria data into a prompt-indexed map."""
        if not self.criteria_file.exists():
            return {}

        criteria_list = load_jsonl(str(self.criteria_file))
        return {item["prompt"]: item for item in criteria_list}

    def _load_references(self) -> Dict[str, Dict[str, Any]]:
        """Load reference articles into a prompt-indexed map."""
        if not self.reference_file.exists():
            return {}

        ref_list = load_jsonl(str(self.reference_file))
        return {item["prompt"]: item for item in ref_list}

    def _format_criteria_for_prompt(self, criteria_data: Dict[str, Any]) -> str:
        """Format criteria data as JSON string for prompt."""
        criteria_dict = criteria_data.get("criterions", {})
        criteria_for_prompt = {}

        for dim, criterions_list in criteria_dict.items():
            if not isinstance(criterions_list, list):
                continue

            criteria_for_prompt[dim] = []
            for crit_item in criterions_list:
                if isinstance(crit_item, dict) and "criterion" in crit_item:
                    criteria_for_prompt[dim].append({
                        "criterion": crit_item["criterion"],
                        "explanation": crit_item.get("explanation", ""),
                    })

        return json.dumps(criteria_for_prompt, ensure_ascii=False, indent=2)

    def _clean_article(self, article_text: str, prompt: str) -> str:
        """Clean and format raw article text."""
        try:
            cleaner = ArticleCleaner(self.clean_agent)
            # Create a temporary item for cleaning
            temp_item = {
                "id": "temp_clean",
                "prompt": prompt,
                "article": article_text,
            }
            # Use clean_single method with minimal parameters
            result = cleaner.clean_single(
                item=temp_item,
                output_file=None,
                processed_ids=None,
                file_lock=None,
                pbar_lock=None,
                pbar=None,
                max_retries=3,
                language=self.language,
            )
            # Extract cleaned article from result
            if isinstance(result, dict) and "article" in result:
                return result["article"]
            elif isinstance(result, str):
                return result
            else:
                # If cleaning failed, return original
                return article_text
        except Exception as e:
            # If cleaning fails, return original
            return article_text

    def _score_article(
        self,
        target_article: str,
        reference_article: str,
        task_prompt: str,
        criteria_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Score target article against reference using LLM judge.

        Returns:
            Dictionary with scores for each dimension and overall score.
        """
        criteria_list_str = self._format_criteria_for_prompt(criteria_data)

        # Build scoring prompt
        user_prompt = self.score_prompt_template.format(
            task_prompt=task_prompt,
            article_1=target_article,
            article_2=reference_article,
            criteria_list=criteria_list_str,
        )

        # Call LLM with retries
        llm_output_json = None
        retry_count = 0

        while retry_count < self.max_retries and llm_output_json is None:
            try:
                llm_response_str = self.llm_client.generate(
                    user_prompt=user_prompt,
                    system_prompt="",
                )

                # Extract JSON from response
                json_str = extract_json_from_markdown(llm_response_str)
                if not json_str:
                    raise ValueError("Failed to extract JSON from LLM response")

                llm_output_json = json.loads(json_str)

                # Validate expected dimensions
                expected_dims = [
                    "comprehensiveness",
                    "insight",
                    "instruction_following",
                    "readability",
                ]
                missing_dims = [
                    d for d in expected_dims
                    if d not in llm_output_json
                ]
                if missing_dims:
                    raise ValueError(f"Missing dimensions: {missing_dims}")

            except Exception as e:
                retry_count += 1
                if retry_count >= self.max_retries:
                    raise RuntimeError(
                        f"Failed to get valid score after {self.max_retries} retries: {e}"
                    )

        # Calculate weighted scores
        scores = calculate_weighted_scores(
            llm_output_json, criteria_data, self.language
        )

        # Calculate normalized scores
        target_total = scores["target"]["total"]
        reference_total = scores["reference"]["total"]

        overall_score = 0.0
        if target_total + reference_total > 0:
            overall_score = target_total / (target_total + reference_total)

        # Calculate per-dimension normalized scores
        normalized_dims = {}
        for dim in expected_dims:
            dim_key = f"{dim}_weighted_avg"
            target_score = scores["target"]["dims"].get(dim_key, 0)
            reference_score = scores["reference"]["dims"].get(dim_key, 0)

            if target_score + reference_score > 0:
                normalized_dims[dim] = target_score / (target_score + reference_score)
            else:
                normalized_dims[dim] = 0.0

        return {
            "overall_score": overall_score,
            "comprehensiveness": normalized_dims.get("comprehensiveness", 0.0),
            "insight": normalized_dims.get("insight", 0.0),
            "instruction_following": normalized_dims.get("instruction_following", 0.0),
            "readability": normalized_dims.get("readability", 0.0),
            "raw_scores": scores,
        }

    def reset(
        self, seed: Optional[int] = None
    ) -> Tuple[str, Dict[str, Any]]:
        """Reset environment to a new task.

        Returns:
            observation: Task description string
            info: Dictionary with task metadata
        """
        super().reset(seed=seed)

        if seed is not None:
            self._rng.seed(seed)
            self._current_idx = seed % self.num_examples
        else:
            self._current_idx = self._cursor % self.num_examples
            self._cursor += 1

        self._current_task = self.dataset[self._current_idx]
        self._episode_steps = 0
        self._done = False

        task_prompt = self._current_task.get("prompt", "")
        task_id = self._current_task.get("id", self._current_idx)

        # Load criteria and reference for this task
        self._current_criteria = self._criteria_map.get(task_prompt)
        self._current_reference = self._reference_map.get(task_prompt)

        # Build observation
        obs_parts = [
            "You are working on a Deep Research Bench task.",
            f"\nTask ID: {task_id}",
            f"\nResearch Task:\n{task_prompt}",
        ]

        if self._current_reference:
            ref_article = self._current_reference.get("article", "")
            obs_parts.append(
                f"\n\nReference Article (for comparison):\n{ref_article[:2000]}..."
                if len(ref_article) > 2000
                else f"\n\nReference Article:\n{ref_article}"
            )

        obs_parts.append(
            "\n\nProvide your research report as the final answer. "
            "The report will be evaluated against the reference article "
            "on Comprehensiveness, Insight, Instruction Following, and Readability."
        )

        observation = "\n".join(obs_parts)

        info = {
            "index": self._current_idx,
            "task_id": task_id,
            "task_prompt": task_prompt,
            "language": self.language,
            "has_criteria": self._current_criteria is not None,
            "has_reference": self._current_reference is not None,
        }

        return observation, info

    def step(
        self, action: str
    ) -> Tuple[str, SupportsFloat, bool, bool, Dict[str, Any]]:
        """Evaluate the submitted research report.

        Args:
            action: The research report text to evaluate

        Returns:
            observation: Feedback string
            reward: Overall score (0.0 to 1.0)
            terminated: True (evaluation is terminal)
            truncated: False
            info: Detailed scoring information
        """
        if self._current_task is None:
            raise RuntimeError("Environment not reset. Call reset() first.")

        if self._done:
            return (
                "Episode already ended. Call reset() for a new task.",
                0.0,
                True,
                False,
                {"use_tool": False},
            )

        self._episode_steps += 1

        # Check for required data
        task_prompt = self._current_task.get("prompt", "")

        if not self._current_reference:
            self._done = True
            return (
                "Error: No reference article available for this task.",
                0.0,
                True,
                False,
                {"error": "missing_reference", "task_prompt": task_prompt},
            )

        if not self._current_criteria:
            self._done = True
            return (
                "Error: No evaluation criteria available for this task.",
                0.0,
                True,
                False,
                {"error": "missing_criteria", "task_prompt": task_prompt},
            )

        # Get reference article
        reference_article = self._current_reference.get("article", "")

        # Clean the submitted article
        target_article = self._clean_article(action, task_prompt)

        try:
            # Score the article
            scores = self._score_article(
                target_article=target_article,
                reference_article=reference_article,
                task_prompt=task_prompt,
                criteria_data=self._current_criteria,
            )

            overall_score = scores["overall_score"]
            reward = float(overall_score)

            self._done = True

            # Build feedback
            feedback_parts = [
                "Evaluation Complete.",
                f"\nOverall Score: {overall_score:.4f}",
                f"\n  - Comprehensiveness: {scores['comprehensiveness']:.4f}",
                f"\n  - Insight: {scores['insight']:.4f}",
                f"\n  - Instruction Following: {scores['instruction_following']:.4f}",
                f"\n  - Readability: {scores['readability']:.4f}",
                "\nEpisode finished.",
            ]
            observation = "".join(feedback_parts)

            info = {
                "use_tool": False,
                "is_correct": overall_score >= 0.5,  # Binary threshold
                "overall_score": overall_score,
                "comprehensiveness": scores["comprehensiveness"],
                "insight": scores["insight"],
                "instruction_following": scores["instruction_following"],
                "readability": scores["readability"],
                "raw_scores": scores["raw_scores"],
                "target_article": target_article,
                "reference_article": reference_article,
                "task_prompt": task_prompt,
                "steps": self._episode_steps,
            }

            return observation, reward, True, False, info

        except Exception as e:
            self._done = True
            return (
                f"Error during evaluation: {str(e)}",
                0.0,
                True,
                False,
                {
                    "error": str(e),
                    "task_prompt": task_prompt,
                    "steps": self._episode_steps,
                },
            )

    def sample_random_action(self) -> str:
        """Sample a random (placeholder) action."""
        return "This is a placeholder research report. " * 50

    def spawn(self, same_state: bool = False, **kwargs) -> "DeepResearchBenchEnv":
        """Spawn a new environment instance with same or modified config.

        Args:
            same_state: If True, copy current episode state
            **kwargs: Override configuration parameters

        Returns:
            New DeepResearchBenchEnv instance
        """
        new_env = DeepResearchBenchEnv(
            data_dir=kwargs.get("data_dir", self.data_dir),
            query_file=kwargs.get("query_file", "data/prompt_data/query.jsonl"),
            criteria_file=kwargs.get("criteria_file", "data/criteria_data/criteria.jsonl"),
            reference_file=kwargs.get("reference_file", "data/test_data/cleaned_data/reference.jsonl"),
            raw_data_dir=kwargs.get("raw_data_dir", "data/test_data/raw_data"),
            cleaned_data_dir=kwargs.get("cleaned_data_dir", "data/test_data/cleaned_data"),
            max_steps=kwargs.get("max_steps", self.max_steps),
            language=kwargs.get("language", self.language),
            max_retries=kwargs.get("max_retries", self.max_retries),
            score_model_name=kwargs.get("score_model_name", self.score_model_name),
            clean_model_name=kwargs.get("clean_model_name", self.clean_model_name),
            seed=kwargs.get("seed", self.seed),
        )

        if same_state:
            new_env._cursor = self._cursor
            new_env._episode_steps = self._episode_steps
            new_env._done = self._done
            new_env._current_idx = self._current_idx
            new_env._current_task = self._current_task
            new_env._current_criteria = self._current_criteria
            new_env._current_reference = self._current_reference

        return new_env
