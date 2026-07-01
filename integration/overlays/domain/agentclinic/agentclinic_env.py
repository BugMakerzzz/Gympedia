"""GEM environment wrapper for AgentClinic.

The original AgentClinic (agentclinic.py) simulates a clinical consultation
between a *doctor* agent (the model under test) and a set of environment-driven
agents: a ``PatientAgent`` (answers questions), a ``MeasurementAgent`` (returns
test results) and a moderator (``compare_results``) that judges whether the
final diagnosis is correct.

This wrapper keeps the original evaluation logic untouched and only re-roles the
doctor as the external GEM policy:

- ``reset()`` loads one OSCE scenario and returns the doctor instructions.
- each ``step(action)`` consumes the doctor's dialogue turn and returns the
  patient (or measurement) reply as the next observation, exactly mirroring the
  ``main()`` loop in agentclinic.py.
- the episode terminates when the doctor outputs ``DIAGNOSIS READY`` (reward
  1.0/0.0 from the original moderator) or the inference budget is exhausted.

The original module imports ``anthropic``/``replicate`` at top level and routes
every agent call through ``query_model`` (legacy ``openai==0.28`` API). We stub
the missing SDKs and replace ``query_model`` with the repo-standard
``gem.utils.model.Model`` so patient/measurement/moderator agents run through the
shared LLM backend.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, SupportsFloat, Tuple

from gem.core import Env
from gem.utils.model import Model


_ROOT = Path(__file__).resolve().parent

# Datasets that ship with the repo (MIMIC-IV requires PhysioNet approval).
_DATASET_FILES = {
    "MedQA": "agentclinic_medqa.jsonl",
    "MedQA_Ext": "agentclinic_medqa_extended.jsonl",
    "NEJM": "agentclinic_nejm.jsonl",
    "NEJM_Ext": "agentclinic_nejm_extended.jsonl",
}


@contextmanager
def _chdir(path: Path):
    """Temporarily switch cwd (scenario loaders open relative jsonl paths)."""
    prev = os.getcwd()
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(prev)


def _ensure_optional_stubs() -> None:
    """Provide stub modules for optional SDKs that agentclinic imports."""
    for name in ("anthropic", "replicate"):
        if name in sys.modules:
            continue
        try:
            found = importlib.util.find_spec(name) is not None
        except (ValueError, ModuleNotFoundError):
            found = False
        if not found:
            sys.modules[name] = types.ModuleType(name)


def _load_agentclinic_module():
    """Import the vendored agentclinic.py as an isolated module."""
    _ensure_optional_stubs()
    module_path = _ROOT / "agentclinic.py"
    spec = importlib.util.spec_from_file_location("agentclinic_original", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class AgentClinicEnv(Env):
    """AgentClinic clinical consultation in the GEM interface.

    The GEM policy plays the *doctor*. The environment owns the patient,
    measurement and moderator agents (all backed by ``gem.utils.model.Model``).
    """

    def __init__(
        self,
        dataset: str = "MedQA",
        num_scenarios: Optional[int] = None,
        total_inferences: int = 20,
        patient_llm: str = "gpt-4o-mini",
        measurement_llm: str = "gpt-4o-mini",
        moderator_llm: str = "gpt-4o-mini",
        doctor_bias: str = "None",
        patient_bias: str = "None",
        doctor_image_request: bool = False,
        max_tokens: int = 256,
        temperature: float = 0.05,
        seed: int = 0,
        **_,
    ):
        super().__init__()
        if dataset not in _DATASET_FILES:
            raise ValueError(
                f"Unsupported AgentClinic dataset '{dataset}'. "
                f"Choose from {sorted(_DATASET_FILES)}."
            )

        self.seed = seed
        self.dataset = dataset
        self.total_inferences = total_inferences
        # Expose the consultation budget so rollout drivers (e.g. infer.py)
        # size the episode to the full doctor inference budget.
        self.max_steps = total_inferences
        self.patient_llm = patient_llm
        self.measurement_llm = measurement_llm
        self.moderator_llm = moderator_llm
        self.doctor_bias = doctor_bias
        self.patient_bias = patient_bias
        self.doctor_image_request = doctor_image_request
        self.max_tokens = max_tokens
        self.temperature = temperature

        self._idx = 0
        self._ac = _load_agentclinic_module()
        self._patch_query_model()
        self._scenario_loader = self._build_scenario_loader(dataset)

        available = self._scenario_loader.num_scenarios
        self.num_scenarios = available if num_scenarios is None else min(num_scenarios, available)
        if self.num_scenarios <= 0:
            raise ValueError("No AgentClinic scenarios loaded.")

        # runtime episode state
        self._scenario = None
        self._patient_agent = None
        self._meas_agent = None
        self._doctor_agent = None
        self._infs = 0
        self._scenario_id = 0

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _model_cache(self) -> dict[str, Model]:
        if not hasattr(self, "_models"):
            self._models: dict[str, Model] = {}
        return self._models

    def _get_model(self, model_name: str) -> Model:
        cache = self._model_cache()
        if model_name not in cache:
            cfg = SimpleNamespace(
                model_name=model_name,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                seed=self.seed,
            )
            cache[model_name] = Model(cfg)
        return cache[model_name]

    def _patch_query_model(self) -> None:
        """Route the original agents' LLM calls through gem.utils.model.Model."""

        def query_model(model_str, prompt, system_prompt, *args, **kwargs):
            model = self._get_model(model_str)
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            return model.generate(messages) or ""

        self._ac.query_model = query_model

    def _build_scenario_loader(self, dataset: str):
        loaders = {
            "MedQA": "ScenarioLoaderMedQA",
            "MedQA_Ext": "ScenarioLoaderMedQAExtended",
            "NEJM": "ScenarioLoaderNEJM",
            "NEJM_Ext": "ScenarioLoaderNEJMExtended",
        }
        loader_cls = getattr(self._ac, loaders[dataset])
        with _chdir(_ROOT):
            return loader_cls()

    def __len__(self) -> int:
        return self.num_scenarios

    # ------------------------------------------------------------------
    # Observation building
    # ------------------------------------------------------------------

    def _doctor_instructions(self) -> str:
        return self._doctor_agent.system_prompt()

    def _build_reset_observation(self) -> str:
        return (
            f"{self._doctor_instructions()}\n\n"
            "The clinical consultation begins now. You are the doctor. "
            "Ask the patient a question, request a test with "
            '"REQUEST TEST: [test]", or once confident give your final answer '
            'with "DIAGNOSIS READY: [diagnosis]".'
        )

    # ------------------------------------------------------------------
    # reset
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            idx = seed % self.num_scenarios
        else:
            idx = self._idx
            self._idx = (self._idx + 1) % self.num_scenarios

        self._scenario_id = idx
        scenario = self._scenario_loader.get_scenario(id=idx)
        self._scenario = scenario

        self._meas_agent = self._ac.MeasurementAgent(
            scenario=scenario, backend_str=self.measurement_llm
        )
        self._patient_agent = self._ac.PatientAgent(
            scenario=scenario,
            bias_present=self.patient_bias,
            backend_str=self.patient_llm,
        )
        self._doctor_agent = self._ac.DoctorAgent(
            scenario=scenario,
            bias_present=self.doctor_bias,
            backend_str=self.patient_llm,
            max_infs=self.total_inferences,
            img_request=self.doctor_image_request,
        )
        self._infs = 0

        observation = self._build_reset_observation()
        info = {
            "task_type": "agentclinic",
            "dataset": self.dataset,
            "scenario_id": idx,
            "total_inferences": self.total_inferences,
            "correct_diagnosis": scenario.diagnosis_information(),
        }
        return observation, info

    # ------------------------------------------------------------------
    # step — mirrors the agentclinic.py main() consultation loop
    # ------------------------------------------------------------------

    def step(self, action: Any) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._scenario is None:
            return "No active AgentClinic episode. Call reset() first.", 0.0, True, True, {
                "error": "no_active_episode"
            }

        doctor_dialogue = action if isinstance(action, str) else str(action)
        self._infs += 1
        self._doctor_agent.infs = self._infs

        base_info = {
            "task_type": "agentclinic",
            "dataset": self.dataset,
            "scenario_id": self._scenario_id,
            "inferences_used": self._infs,
            "total_inferences": self.total_inferences,
        }

        # Doctor committed to a diagnosis -> moderator judges correctness.
        if "DIAGNOSIS READY" in doctor_dialogue:
            correct_diagnosis = self._scenario.diagnosis_information()
            verdict = self._ac.compare_results(
                doctor_dialogue, correct_diagnosis, self.moderator_llm, None
            )
            correct = verdict == "yes"
            reward = 1.0 if correct else 0.0
            self._scenario = None
            observation = (
                "AgentClinic consultation complete.\n"
                f"correct: {correct}\n"
                f"correct_diagnosis: {correct_diagnosis}"
            )
            return observation, reward, True, False, {
                **base_info,
                "diagnosis_made": True,
                "correct": correct,
                "correct_diagnosis": correct_diagnosis,
                "reward": reward,
            }

        # Out of inference budget without a diagnosis -> failed episode.
        if self._infs >= self.total_inferences:
            self._scenario = None
            return (
                "Maximum inferences reached without a diagnosis.",
                0.0,
                True,
                True,
                {**base_info, "diagnosis_made": False, "correct": False, "reward": 0.0},
            )

        # Otherwise advance the simulation: measurement request or patient reply.
        if "REQUEST TEST" in doctor_dialogue:
            reply = self._meas_agent.inference_measurement(doctor_dialogue)
            self._patient_agent.add_hist(reply)
            speaker = "Measurement"
        else:
            reply = self._patient_agent.inference_patient(doctor_dialogue)
            self._meas_agent.add_hist(reply)
            speaker = "Patient"

        observation = f"{speaker}: {reply}"
        # The original loop nudges the doctor on its last allowed turn.
        if self._infs == self.total_inferences - 1:
            observation = (
                "This is the final question. Please provide a diagnosis.\n" + observation
            )

        return observation, 0.0, False, False, {
            **base_info,
            "diagnosis_made": False,
            "speaker": speaker,
            "remaining_inferences": self.total_inferences - self._infs,
        }
