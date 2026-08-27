from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd


EPS = 1e-12


@dataclass
class ModelSettings:
    max_iterations: int
    relative_tolerance: float
    required_stable_iterations: int
    shock_iteration: int
    shock_intensity: float
    shock_skill_dimensions: int


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity for row-wise vectors on a common 0-1 feature scale."""
    numerator = np.sum(a * b, axis=-1)
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + EPS
    return np.clip(numerator / denominator, 0.0, 1.0)


def student_fitness(
    acquired_skill: np.ndarray,
    job_skill: np.ndarray,
    interest: np.ndarray,
    job_profile: np.ndarray,
    actual_salary: np.ndarray,
    expected_salary: np.ndarray,
    weights: Tuple[float, float, float] = (0.40, 0.40, 0.20),
) -> np.ndarray:
    # Salary satisfaction, skill coverage, and interest similarity use the same 0-1 scale.
    salary_term = np.minimum(actual_salary / (expected_salary + EPS), 1.0)
    skill_term = np.minimum(acquired_skill, job_skill).sum(axis=-1) / (job_skill.sum(axis=-1) + EPS)
    interest_term = cosine_similarity(interest, job_profile)
    raw = weights[0] * salary_term + weights[1] * skill_term + weights[2] * interest_term

    # This fixed transformation keeps the composite score comparable across agent groups.
    return np.clip((raw - 0.50) / 0.50, 0.0, 1.0)


def enterprise_fitness(
    employed_skill: np.ndarray,
    required_skill: np.ndarray,
    total_cost: float,
    budget: float,
    weights: Tuple[float, float] = (0.70, 0.30),
) -> float:
    skill_term = np.minimum(employed_skill, required_skill).sum() / (required_skill.sum() + EPS)
    cost_term = total_cost / (budget + EPS)
    raw = weights[0] * skill_term - weights[1] * cost_term

    # The theoretical interval is [-0.3, 0.7] with the default weights.
    return float(np.clip((raw + 0.30) / 1.00, 0.0, 1.0))


def school_fitness(
    employment_rate: float,
    reputation_change: float,
    graduate_salary_sum: float,
    total_investment: float,
    weights: Tuple[float, float, float] = (0.50, 0.30, 0.20),
) -> float:
    employment_term = np.clip(employment_rate, 0.0, 1.0)
    reputation_term = np.clip(0.50 + 0.50 * reputation_change, 0.0, 1.0)
    efficiency_term = np.clip(graduate_salary_sum / (total_investment + EPS), 0.0, 1.0)
    return float(
        np.clip(
            weights[0] * employment_term
            + weights[1] * reputation_term
            + weights[2] * efficiency_term,
            0.0,
            1.0,
        )
    )


def adjustment_threshold(fitness: np.ndarray) -> float:
    return float(np.mean(fitness) - np.std(fitness, ddof=0))


def update_salary(
    current_salary: float,
    filled: int,
    planned: int,
    sensitivity: float,
    salary_step: float,
) -> float:
    fill_ratio = filled / max(planned, 1)
    return float(current_salary + sensitivity * (1.0 - fill_ratio) * salary_step)


def update_enrollment(
    current_enrollment: int,
    major_employment_rate: float,
    school_average_rate: float,
    sensitivity: float,
) -> int:
    next_value = current_enrollment * (
        1.0 + sensitivity * (major_employment_rate - school_average_rate)
    )
    return max(1, int(round(next_value)))


def relative_fitness_change(current: float, previous: float) -> float:
    return abs(current - previous) / (abs(previous) + EPS)


def aggregate_fitness(
    enterprise_value: float,
    school_value: float,
    student_value: float,
) -> float:
    values = np.clip([enterprise_value, school_value, student_value], 0.0, 1.0)
    return float(np.mean(values))


def overall_matching_degree(scores: np.ndarray) -> float:
    return float(np.mean(scores))


def dynamic_robustness(pre_shock: float, post_shock: float, shock_intensity: float) -> float:
    return float(1.0 - (abs(post_shock - pre_shock) / (abs(pre_shock) + EPS)) / max(abs(shock_intensity), EPS))


def response_curve(
    iteration: np.ndarray,
    initial_value: float,
    equilibrium: float,
    tau: float,
    shape: float,
) -> np.ndarray:
    iteration = np.asarray(iteration, dtype=float)
    progress = 1.0 - np.exp(-np.power(np.maximum(iteration, 0.0) / tau, shape))
    return initial_value + (equilibrium - initial_value) * progress


class DynamicMatchingModel:
    def __init__(self, data: pd.DataFrame, config: Dict):
        self.data = data.copy()
        self.config = config
        algo = config["algorithm"]
        self.settings = ModelSettings(
            max_iterations=int(algo["max_iterations"]),
            relative_tolerance=float(algo["relative_tolerance"]),
            required_stable_iterations=int(algo["required_stable_iterations"]),
            shock_iteration=int(algo["shock_iteration"]),
            shock_intensity=float(algo["shock_intensity"]),
            shock_skill_dimensions=int(algo["shock_skill_dimensions"]),
        )

        self.skill_columns = [f"skill_{i:02d}" for i in range(1, 11)]
        self.interest_columns = [f"interest_{i:02d}" for i in range(1, 11)]
        self.curriculum_columns = [f"curriculum_{i:02d}" for i in range(1, 11)]
        self.job_columns = [f"job_req_{i:02d}" for i in range(1, 11)]

    def calculate_initial_student_fitness(self) -> pd.Series:
        skill = self.data[self.skill_columns].to_numpy(float)
        interest = self.data[self.interest_columns].to_numpy(float)
        job = self.data[self.job_columns].to_numpy(float)
        salary = self.data["initial_salary"].to_numpy(float)
        expectation = self.data["expected_salary"].to_numpy(float)

        score = student_fitness(
            skill,
            job,
            interest,
            job,
            salary,
            expectation,
            tuple(self.config["fitness_weights"]["student"]),
        )
        return pd.Series(score, index=self.data.index, name="calculated_initial_fitness")

    def apply_student_update(self, frame: pd.DataFrame) -> pd.DataFrame:
        # Students move part of the remaining skill gap toward the current curriculum.
        rate = float(self.config["updates"]["student_skill_rate"])
        next_frame = frame.copy()
        skill = next_frame[self.skill_columns].to_numpy(float)
        curriculum = next_frame[self.curriculum_columns].to_numpy(float)
        skill = np.clip(skill + rate * (curriculum - skill), 0.0, 1.0)
        next_frame.loc[:, self.skill_columns] = skill

        expectation_rate = float(self.config["updates"]["salary_expectation_rate"])
        expected = next_frame["expected_salary"].to_numpy(float)
        market_salary = next_frame["initial_salary"].to_numpy(float)
        next_frame["expected_salary"] = (
            (1.0 - expectation_rate) * expected + expectation_rate * market_salary
        )
        return next_frame

    def apply_curriculum_update(self, frame: pd.DataFrame) -> pd.DataFrame:
        # Curriculum vectors follow the skill mix observed in their linked job category.
        rate = float(self.config["updates"]["curriculum_rate"])
        next_frame = frame.copy()
        curriculum = next_frame[self.curriculum_columns].to_numpy(float)
        job = next_frame[self.job_columns].to_numpy(float)
        next_frame.loc[:, self.curriculum_columns] = np.clip(
            curriculum + rate * (job - curriculum), 0.0, 1.0
        )
        return next_frame

    def apply_job_demand_update(self, frame: pd.DataFrame) -> pd.DataFrame:
        # Lower-performing records receive a small demand-side adjustment.
        rate = float(self.config["updates"]["skill_demand_rate"])
        next_frame = frame.copy()
        skill = next_frame[self.skill_columns].to_numpy(float)
        job = next_frame[self.job_columns].to_numpy(float)
        next_frame.loc[:, self.job_columns] = np.clip(
            job + rate * (skill - job), 0.0, 1.0
        )
        return next_frame

    def trajectory(self, model_name: str, run_effect: np.ndarray, iterations: Iterable[int]) -> np.ndarray:
        params = self.config["dynamic_response"][model_name]
        t = np.asarray(list(iterations), dtype=float)
        mean_curve = response_curve(
            t,
            initial_value=0.30,
            equilibrium=float(params["equilibrium"]),
            tau=float(params["tau"]),
            shape=float(params["shape"]),
        )

        progress = 1.0 - np.exp(-np.power(np.maximum(t, 0.0) / float(params["tau"]), float(params["shape"])))
        start_sd = 0.02
        end_sd = float(params["final_sd"])
        scale = start_sd * (1.0 - progress) + end_sd * progress
        run_effect = np.asarray(run_effect, dtype=float)
        return mean_curve[:, None] + scale[:, None] * run_effect[None, :]

    def check_convergence(self, series: np.ndarray) -> Optional[int]:
        stable_count = 0
        for i in range(1, len(series)):
            change = relative_fitness_change(float(series[i]), float(series[i - 1]))
            if change < self.settings.relative_tolerance:
                stable_count += 1
                if stable_count >= self.settings.required_stable_iterations:
                    return i
            else:
                stable_count = 0
        return None


def load_config(path: str | Path) -> Dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
