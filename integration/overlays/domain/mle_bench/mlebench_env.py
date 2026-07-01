"""
GEM-style environment wrapper for MLE-Bench evaluation.
Minimal changes to existing mlebench logic.
"""

import json
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple

from mlebench.data import is_dataset_prepared
from mlebench.grade import grade_csv
from mlebench.registry import Competition, Registry
from mlebench.registry import registry as DEFAULT_REGISTRY
from mlebench.utils import get_logger

logger = get_logger(__name__)


class MLEBenchEnv:
    """
    GEM-style environment for MLE-Bench evaluation.
    One instance = one competition episode.
    """

    def __init__(
        self,
        competition_ids: Optional[list[str]] = None,
        split: str = "lite",
        data_dir: Optional[str] = None,
        registry: Optional[Registry] = None,
    ):
        """
        Initialize MLE-Bench environment.

        Args:
            competition_ids: List of competition IDs to evaluate. If None, uses split.
            split: Which split to use ('lite' for low complexity competitions, or 'all').
            data_dir: Path to the data directory containing competition data.
            registry: Custom registry instance. If None, uses default registry.
        """
        # Setup registry
        if registry is not None:
            self.registry = registry
        elif data_dir is not None:
            self.registry = DEFAULT_REGISTRY.set_data_dir(Path(data_dir))
        else:
            self.registry = DEFAULT_REGISTRY

        # Load competition IDs
        if competition_ids is not None:
            self.competition_ids = competition_ids
        elif split == "lite":
            self.competition_ids = self.registry.get_lite_competition_ids()
        elif split == "all":
            self.competition_ids = self.registry.list_competition_ids()
        else:
            raise ValueError(
                f"Invalid split '{split}'. Must be 'lite', 'all', or provide competition_ids."
            )

        # State
        self.current_idx = 0
        self.current_competition = None
        self.current_competition_id = None

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict]:
        """
        Load the next competition to evaluate.

        Returns:
            observation: Competition description and task prompt
            info: Contains competition_id, competition metadata, etc.
        """
        if self.current_idx >= len(self.competition_ids):
            return "ALL_DONE", {"completed": True}

        competition_id = self.competition_ids[self.current_idx]
        competition = self.registry.get_competition(competition_id)

        # Check if dataset is prepared
        if not is_dataset_prepared(competition, grading_only=True):
            logger.warning(
                f"Dataset for competition `{competition_id}` is not prepared! "
                f"Skipping. Run `mlebench prepare -c {competition_id}` to prepare it."
            )
            self.current_idx += 1
            return self.reset(seed)

        self.current_competition = competition
        self.current_competition_id = competition_id

        # Build observation with competition description and task
        observation = self._build_observation(competition)

        info = {
            "competition_id": competition_id,
            "competition_name": competition.name,
            "competition_type": competition.competition_type,
            "sample_submission_path": str(competition.sample_submission),
            "public_data_dir": str(competition.public_dir),
        }

        self.current_idx += 1
        return observation, info

    def _build_observation(self, competition: Competition) -> str:
        """
        Build the initial observation/prompt for the competition.
        """
        prompt_parts = [
            "# MLE-Bench Competition Task",
            "",
            f"## Competition: {competition.name}",
            f"**Competition ID**: {competition.id}",
            f"**Type**: {competition.competition_type}",
            "",
            "## Description",
            competition.description,
            "",
            "## Task",
            "You are participating in a machine learning competition. Your goal is to:",
            "1. Analyze the competition data and problem",
            "2. Develop a machine learning solution",
            "3. Generate predictions and submit them in the required format",
            "",
            f"## Data Location",
            f"The competition data is available at: {competition.public_dir}",
            "",
            f"## Submission Format",
            f"A sample submission file is provided at: {competition.sample_submission}",
            "Your submission must follow the same format as the sample submission.",
            "",
            "## Instructions",
            "When you have generated your predictions:",
            "1. Save them as a CSV file in the correct format",
            "2. Provide the path to your submission file",
            "",
            "Your submission will be evaluated using the competition's official grading metric.",
        ]

        return "\n".join(prompt_parts)

    def step(self, action: Any) -> Tuple[str, float, bool, bool, dict]:
        """
        Evaluate a submission for the current competition.

        Args:
            action: Either a path to a submission CSV file (str/Path),
                   or a dict with 'submission_path' key

        Returns:
            observation: Feedback about the submission
            reward: Score normalized to [0, 1] based on medal thresholds
            terminated: Always True (single-step episodes)
            truncated: True if error occurred
            info: Detailed grading report
        """
        if self.current_competition is None:
            return (
                "No competition loaded. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "No competition loaded"},
            )

        # Parse action to get submission path
        if isinstance(action, dict):
            submission_path = Path(action.get("submission_path", ""))
        elif isinstance(action, (str, Path)):
            submission_path = Path(action)
        else:
            return (
                f"Invalid action type: {type(action)}. Expected path to submission file.",
                0.0,
                True,
                True,
                {"error": "invalid_action_type"},
            )

        # Validate submission file exists
        if not submission_path.exists():
            observation = f"Submission file not found: {submission_path}"
            return (
                observation,
                0.0,
                True,
                True,
                {
                    "error": "submission_not_found",
                    "competition_id": self.current_competition_id,
                    "submission_path": str(submission_path),
                },
            )

        # Grade the submission
        try:
            report = grade_csv(submission_path, self.current_competition)

            # Calculate reward based on medals and performance
            reward = self._calculate_reward(report)

            # Build observation with results
            observation = self._build_result_observation(report)

            info = {
                "competition_id": self.current_competition_id,
                "score": report.score,
                "gold_medal": report.gold_medal,
                "silver_medal": report.silver_medal,
                "bronze_medal": report.bronze_medal,
                "any_medal": report.any_medal,
                "above_median": report.above_median,
                "valid_submission": report.valid_submission,
                "is_lower_better": report.is_lower_better,
                "gold_threshold": report.gold_threshold,
                "silver_threshold": report.silver_threshold,
                "bronze_threshold": report.bronze_threshold,
                "median_threshold": report.median_threshold,
                "report": report.to_dict(),
            }

            terminated = True
            truncated = False

        except Exception as e:
            observation = f"Error grading submission: {str(e)}"
            reward = 0.0
            terminated = True
            truncated = True
            info = {
                "error": str(e),
                "competition_id": self.current_competition_id,
                "submission_path": str(submission_path),
            }

        # Clear current competition state
        self.current_competition = None
        self.current_competition_id = None

        return observation, reward, terminated, truncated, info

    def _calculate_reward(self, report) -> float:
        """
        Calculate reward based on competition performance.

        Reward scheme:
        - Gold medal: 1.0
        - Silver medal: 0.75
        - Bronze medal: 0.5
        - Above median: 0.25
        - Valid submission: 0.1
        - Invalid submission: 0.0
        """
        if not report.valid_submission:
            return 0.0

        if report.gold_medal:
            return 1.0
        elif report.silver_medal:
            return 0.75
        elif report.bronze_medal:
            return 0.5
        elif report.above_median:
            return 0.25
        else:
            return 0.1

    def _build_result_observation(self, report) -> str:
        """Build observation text with grading results."""
        if not report.valid_submission:
            return f"Invalid submission for competition {report.competition_id}."

        medal_status = []
        if report.gold_medal:
            medal_status.append("🥇 GOLD MEDAL")
        elif report.silver_medal:
            medal_status.append("🥈 SILVER MEDAL")
        elif report.bronze_medal:
            medal_status.append("🥉 BRONZE MEDAL")
        elif report.above_median:
            medal_status.append("✓ Above Median")
        else:
            medal_status.append("Below Median")

        direction = "lower is better" if report.is_lower_better else "higher is better"

        result_parts = [
            f"# Evaluation Results for {report.competition_id}",
            "",
            f"**Status**: {' '.join(medal_status)}",
            f"**Score**: {report.score} ({direction})",
            "",
            "## Thresholds",
            f"- Gold: {report.gold_threshold}",
            f"- Silver: {report.silver_threshold}",
            f"- Bronze: {report.bronze_threshold}",
            f"- Median: {report.median_threshold}",
        ]

        return "\n".join(result_parts)

    def close(self):
        """Clean up resources."""
        pass

    def __len__(self) -> int:
        """Return the number of competitions in the environment."""
        return len(self.competition_ids)
