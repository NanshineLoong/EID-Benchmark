"""Evaluation metrics for diagnosis accuracy."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Any, TYPE_CHECKING

from eid.agents import create_agent

if TYPE_CHECKING:
    from eid.config import ModelConfig

logger = logging.getLogger(__name__)


class Metric(ABC):
    """Abstract base class for evaluation metrics."""

    @abstractmethod
    def compare(self, prediction: str, ground_truth: str) -> tuple[dict[str, Any], bool]:
        """Compare prediction with ground truth.

        Args:
            prediction: Model's prediction/diagnosis
            ground_truth: Ground truth answer

        Returns:
            Tuple of (result_dict, is_correct)
        """
        pass

    def summarize(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Summarize evaluation results.

        Args:
            results: List of result dictionaries from compare()

        Returns:
            Summary statistics dictionary
        """
        if not results:
            return {
                "total_items": 0,
                "top1_accuracy": 0.0,
                "avg_information_coverage_rate": 0.0,
                "avg_pooled_coverage_rate": 0.0,
                "avg_patient_coverage": 0.0,
                "avg_exam_coverage": 0.0,
            }

        correct_count = sum(1 for r in results if r.get("is_correct", False))
        total = len(results)

        avg_info_coverage = sum(
            r.get("information_coverage_rate", 0.0) for r in results
        ) / total
        avg_pooled_coverage = sum(
            r.get("pooled_coverage_rate", 0.0) for r in results
        ) / total
        avg_patient_coverage = sum(
            r.get("patient_coverage", 0.0) for r in results
        ) / total
        avg_exam_coverage = sum(
            r.get("exam_coverage", 0.0) for r in results
        ) / total

        return {
            "total_items": total,
            "correct_count": correct_count,
            "top1_accuracy": correct_count / total if total > 0 else 0.0,
            "avg_information_coverage_rate": avg_info_coverage,
            "avg_pooled_coverage_rate": avg_pooled_coverage,
            "avg_patient_coverage": avg_patient_coverage,
            "avg_exam_coverage": avg_exam_coverage,
            "results": results,
        }


class ExactMatchMetric(Metric):
    """Simple exact match metric (case-insensitive)."""

    def compare(self, prediction: str, ground_truth: str) -> tuple[dict[str, Any], bool]:
        """Compare using exact string match (case-insensitive)."""
        pred_clean = prediction.strip().lower()
        gt_clean = ground_truth.strip().lower()

        is_correct = pred_clean == gt_clean

        return {
            "prediction": prediction,
            "ground_truth": ground_truth,
            "is_correct": is_correct,
        }, is_correct


# ---------------------------------------------------------------------------
# Judge prompts.
#
# These are the prompts used to produce the results reported in the paper
# (copied verbatim from the original experiment code, typos included), so
# that numbers obtained with this repository are comparable to the paper.
# ---------------------------------------------------------------------------

_YES_NO_SYSTEM_PROMPT = (
    "You are responsible for determining if the {correct} diagnosis and the doctor "
    "diagnosis are the same disease. Please respond only with Yes or No. Nothing else."
)

_DIFFERENTIAL_RUBRIC = (
    "You will receive a student's answer containing 5 differential diagnoses, as well "
    "as the reference diagnosis. You need to score each diagnosis from the student's "
    "answer according to the following rules:\n\n"
    "2 = The student’s diagnosis exactly matches the reference diagnosis;\n"
    "1 = The student’s diagnosis is a broad category that includes the reference "
    "diagnosis;\n"
    "0 = The student's diagnosis does not meet the criteria for a score of 1 or 2.\n\n"
    "Here is the student’s answer:\n"
    "{student_answer}\n\n"
    "Here is the reference diagnosis:\n"
    "{reference}\n\n"
    "Output Format: Output the scores in the following format.\n"
)

_SCORE_X_FORMAT = "".join(
    f"{i}. Disease {i} name: score X;\n" for i in range(1, 6)
) + "Do not output anything else."

_BOXED_FORMAT = (
    "1. Disease 1 Name: \\boxed{The Score of Disease 1};\n"
    + "".join(
        f"{i}. Disease {i} name: \\boxed{{The Score of Disease {i}}};\n"
        for i in range(2, 6)
    )
    + "Do not output anything else."
)

# Per-dataset judge configuration.
#   kind="yes_no":        direct diagnosis, judge answers Yes/No.
#   kind="differential":  top-5 differential diagnosis, judge scores each item 0/1/2.
JUDGE_CONFIGS: dict[str, dict[str, Any]] = {
    "medqa": {
        "kind": "yes_no",
        "system_prompt": _YES_NO_SYSTEM_PROMPT.format(correct="corrent"),
        "user_template": (
            "\nHere is the correct diagnosis: {reference}\n"
            " Here was the doctor dialogue: {prediction}\nAre these the same?"
        ),
    },
    "derm": {
        "kind": "yes_no",
        "system_prompt": _YES_NO_SYSTEM_PROMPT.format(correct="correct"),
        "user_template": (
            "\nHere is the correct diagnosis: {reference}\n"
            " Here was the doctor's diagnosis: {prediction}\nAre these the same?"
        ),
    },
    "diagnosisarena": {
        "kind": "differential",
        "system_prompt": (
            "You are an expert in diagnosing challenging medical cases. You will be "
            "given a student's ranked differential diagnoses and a reference final "
            "diagnosis, and you must score each diagnosis."
        ),
        "user_prefix": "You are an expert in diagnosing challenging cases. ",
        "output_format": _BOXED_FORMAT,
        "score_pattern": re.compile(r"\\boxed{(.*?)}"),
    },
    "clinicalbench": {
        "kind": "differential",
        "system_prompt": (
            "You are an expert clinician. You will carefully evaluate differential "
            "diagnoses against a reference diagnosis."
        ),
        "user_prefix": "You are an expert clinician. ",
        "ascii_quotes": True,
        "output_format": _SCORE_X_FORMAT,
        "score_pattern": re.compile(r"score\s+(\d+)", re.IGNORECASE),
    },
    "rarearena": {
        "kind": "differential",
        "system_prompt": (
            "You are an expert in the field of rare diseases. You will carefully "
            "evaluate differential diagnoses against a reference rare-disease diagnosis."
        ),
        "user_prefix": "You are an expert in rare disease field. ",
        "output_format": _SCORE_X_FORMAT,
        "score_pattern": re.compile(r"score\s+(\d+)", re.IGNORECASE),
    },
}


class LLMJudgeMetric(Metric):
    """LLM-as-judge metric with the dataset-specific prompts used in the paper.

    A fresh judge agent is created for every case, so judgments never share
    conversation history (and the metric is safe to call from many threads).
    """

    def __init__(self, judge_config: "ModelConfig", dataset_name: str) -> None:
        """Initialize the judge metric.

        Args:
            judge_config: Model configuration for the judge.
            dataset_name: Dataset name; selects the judge prompt and scoring rule.
        """
        name = dataset_name.lower()
        if name not in JUDGE_CONFIGS:
            raise ValueError(f"No judge configuration for dataset: {dataset_name}")
        self.judge_config = judge_config
        self.dataset_name = name
        self.spec = JUDGE_CONFIGS[name]
        self.task_type = (
            "differential_diagnosis" if self.spec["kind"] == "differential" else "diagnosis"
        )

    def _new_judge(self) -> Any:
        """Create an independent judge agent for a single case."""
        return create_agent(
            role_id="judge",
            system_prompt=self.spec["system_prompt"],
            config=self.judge_config,
        )

    def build_prompt(self, prediction: str, ground_truth: str) -> str:
        """Build the user message sent to the judge."""
        if self.spec["kind"] == "yes_no":
            return self.spec["user_template"].format(
                reference=ground_truth, prediction=prediction
            )
        rubric = _DIFFERENTIAL_RUBRIC
        if self.spec.get("ascii_quotes"):
            rubric = rubric.replace("\u2019", "'")
        return (
            self.spec["user_prefix"]
            + rubric.format(student_answer=prediction, reference=ground_truth)
            + self.spec["output_format"]
        )

    @staticmethod
    def parse_yes_no(response: str) -> bool:
        """A judgment is correct only if the judge answers exactly 'Yes'."""
        return response.strip().lower() == "yes"

    def parse_scores(self, response: str) -> list[int]:
        """Extract the per-diagnosis scores (0/1/2) in order."""
        scores: list[int] = []
        for raw in self.spec["score_pattern"].findall(response or ""):
            try:
                scores.append(int(str(raw).strip()))
            except ValueError:
                logger.debug("Unparseable judge score: %r", raw)
        return scores

    def compare(self, prediction: str, ground_truth: str) -> tuple[dict[str, Any], bool]:
        """Judge one case with a fresh judge agent."""
        result: dict[str, Any] = {
            "prediction": prediction,
            "ground_truth": ground_truth,
        }
        try:
            response = self._new_judge().step(self.build_prompt(prediction, ground_truth))
        except Exception as e:  # judge failure counts as incorrect, never string-matched
            logger.warning("LLM judge failed: %s", e)
            result.update({"judge_error": str(e), "is_correct": False})
            if self.spec["kind"] == "differential":
                result.update({"scores": [], "top5_correct": False})
            return result, False

        result["judge_response"] = response
        if self.spec["kind"] == "yes_no":
            is_correct = self.parse_yes_no(response)
        else:
            scores = self.parse_scores(response)
            if not scores:
                logger.warning("Could not parse judge scores: %r", response[:200])
            # Top-1 success: the first listed diagnosis scores 2 (exact match).
            is_correct = bool(scores) and scores[0] == 2
            result["scores"] = scores
            result["top5_correct"] = bool(scores) and max(scores[:5]) == 2
        result["is_correct"] = is_correct
        return result, is_correct

    def summarize(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Summarize results, adding top-5 accuracy for differential tasks."""
        summary = super().summarize(results)
        if self.spec["kind"] == "differential" and results:
            top5 = sum(1 for r in results if r.get("top5_correct", False))
            summary["top5_accuracy"] = top5 / len(results)
        return summary


def get_metric(
    dataset_name: str,
    judge_config: "ModelConfig | None" = None,
) -> Metric:
    """Get the evaluation metric for a dataset.

    Args:
        dataset_name: Name of the dataset
        judge_config: Model config for the LLM judge

    Returns:
        LLMJudgeMetric for the supported datasets, otherwise ExactMatchMetric
    """
    if dataset_name.lower() in JUDGE_CONFIGS and judge_config is not None:
        return LLMJudgeMetric(judge_config=judge_config, dataset_name=dataset_name)
    return ExactMatchMetric()
