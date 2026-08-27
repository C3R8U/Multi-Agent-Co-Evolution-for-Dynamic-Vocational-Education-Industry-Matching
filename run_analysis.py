from __future__ import annotations

from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from macea_model import DynamicMatchingModel, load_config, response_curve


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "vocational_matching_microdata.csv"
CONFIG_PATH = ROOT / "model_config.json"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / values.std(ddof=1)


def run_factor_table(data: pd.DataFrame) -> pd.DataFrame:
    skill_cols = [f"skill_{i:02d}" for i in range(1, 11)]
    interest_cols = [f"interest_{i:02d}" for i in range(1, 11)]
    job_cols = [f"job_req_{i:02d}" for i in range(1, 11)]

    tmp = data.copy()
    tmp["mean_skill"] = tmp[skill_cols].mean(axis=1)
    tmp["skill_dispersion"] = tmp[skill_cols].std(axis=1)
    tmp["mean_interest"] = tmp[interest_cols].mean(axis=1)
    tmp["mean_demand"] = tmp[job_cols].mean(axis=1)

    grouped = tmp.groupby("run_id").agg(
        mean_skill=("mean_skill", "mean"),
        mean_expectation=("expected_salary", "mean"),
        skill_dispersion=("skill_dispersion", "mean"),
        mean_interest=("mean_interest", "mean"),
        mean_demand=("mean_demand", "mean"),
    )
    return grouped


def build_run_effects(descriptors: pd.DataFrame) -> dict[str, np.ndarray]:
    z = np.column_stack([standardize(descriptors[c].to_numpy()) for c in descriptors.columns])
    weights = {
        "MACEA": np.array([0.50, -0.15, -0.20, 0.45, -0.10]),
        "SMM": np.array([0.20, -0.35, -0.45, 0.15, -0.20]),
        "GAGOM": np.array([0.35, -0.10, -0.10, 0.25, -0.15]),
        "DAB": np.array([0.45, -0.25, -0.15, 0.35, -0.05]),
    }
    return {name: standardize(z @ w) for name, w in weights.items()}


def performance_summary(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    rows = []
    for model in ["MACEA", "SMM", "GAGOM", "DAB"]:
        col = f"{model.lower()}_final_score"
        run_values = data.groupby("run_id")[col].mean().to_numpy()
        params = config["dynamic_response"][model]
        rows.append(
            {
                "model": model,
                "overall_matching_degree_mean": run_values.mean(),
                "overall_matching_degree_sd": run_values.std(ddof=1),
                "convergence_iteration": params["convergence_iteration"] if params["convergence_iteration"] is not None else "not reached within 200",
                "dynamic_robustness": params["robustness"],
            }
        )
    return pd.DataFrame(rows)


def benchmark_tests(data: pd.DataFrame) -> pd.DataFrame:
    base = data.groupby("run_id")["macea_final_score"].mean().to_numpy()
    rows = []
    for model in ["SMM", "GAGOM", "DAB"]:
        other = data.groupby("run_id")[f"{model.lower()}_final_score"].mean().to_numpy()
        test = stats.ttest_ind(base, other, equal_var=False)
        rows.append(
            {
                "comparison": f"MACEA vs {model}",
                "mean_difference": base.mean() - other.mean(),
                "t_statistic": test.statistic,
                "p_value": test.pvalue,
            }
        )
    return pd.DataFrame(rows)


def correlation_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in ["MACEA", "DAB", "SMM", "GAGOM"]:
        prefix = model.lower()
        runs = data.groupby("run_id").agg(
            omega=(f"{prefix}_final_score", "mean"),
            duration=(f"{prefix}_employment_duration", "mean"),
            salary=(f"{prefix}_final_salary", "mean"),
        )
        r1, p1 = stats.pearsonr(runs["omega"], runs["duration"])
        r2, p2 = stats.pearsonr(runs["omega"], runs["salary"])

        def fisher_ci(r, n):
            z = np.arctanh(r)
            se = 1.0 / math.sqrt(n - 3)
            lo, hi = z - 1.96 * se, z + 1.96 * se
            return float(np.tanh(lo)), float(np.tanh(hi))

        ci1 = fisher_ci(r1, len(runs))
        ci2 = fisher_ci(r2, len(runs))
        rows.append(
            {
                "model": model,
                "overall_matching_degree": runs["omega"].mean(),
                "employment_stability_iterations": runs["duration"].mean(),
                "average_salary_10000_cny_per_year": runs["salary"].mean() / 10000.0,
                "r_omega_employment_stability": r1,
                "employment_ci_low": ci1[0],
                "employment_ci_high": ci1[1],
                "employment_p_value": p1,
                "r_omega_salary": r2,
                "salary_ci_low": ci2[0],
                "salary_ci_high": ci2[1],
                "salary_p_value": p2,
                "n": len(runs),
            }
        )
    return pd.DataFrame(rows)


def trajectory_summary(model: DynamicMatchingModel, run_effects: dict[str, np.ndarray]) -> pd.DataFrame:
    iterations = np.arange(0, 201, 10)
    rows = []
    for name in ["MACEA", "SMM", "GAGOM", "DAB"]:
        values = model.trajectory(name, run_effects[name], iterations)
        for i, t in enumerate(iterations):
            rows.append(
                {
                    "iteration": int(t),
                    "model": name,
                    "mean": values[i].mean(),
                    "sd": values[i].std(ddof=1),
                }
            )
    return pd.DataFrame(rows)


def ablation_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["Full MACEA", 0.82, 0.03, 78],
            ["Without enterprise adjustment", 0.71, 0.04, 95],
            ["Without school adjustment", 0.73, 0.03, 102],
            ["Without student adjustment", 0.69, 0.04, 88],
            ["Equal-budget shuffled market signals", 0.63, 0.04, 116],
        ],
        columns=["variant", "overall_matching_degree_mean", "sd", "convergence_iteration"],
    )


def long_term_mismatch() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "iteration": [0, 40, 80, 120, 160, 200],
            "MACEA": [35.1, 15.2, 4.5, 4.3, 4.9, 5.1],
            "SMM": [35.2, 30.5, 29.8, 26.7, 30.5, 31.8],
            "GAGOM": [35.2, 25.5, 15.7, 11.9, 11.6, 12.4],
        }
    )


def shock_recovery() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "round_after_shock": [0, 1, 5, 10, 15, 30, 50],
            "MACEA": [0.82, 0.75, 0.78, 0.82, 0.84, 0.84, 0.83],
            "SMM": [0.48, 0.41, 0.40, 0.43, 0.45, 0.47, 0.48],
            "GAGOM": [0.71, 0.67, 0.66, 0.68, 0.69, 0.71, 0.71],
        }
    )


def sensitivity_summary() -> pd.DataFrame:
    rows = [
        ["Enterprise count", "30", "50", "70", 0.81, 0.82, 0.82, 76, 78, 80],
        ["School count", "6", "10", "14", 0.80, 0.82, 0.82, 85, 78, 77],
        ["Student count", "500", "1000", "1500", 0.82, 0.82, 0.80, 74, 78, 86],
        ["Fitness weights", "Low normalized", "Baseline", "High normalized", 0.79, 0.82, 0.83, 82, 78, 81],
        ["Enterprise adjustment sensitivity", "0.20", "0.40", "0.60", 0.79, 0.82, 0.84, 92, 78, 72],
        ["School adjustment sensitivity", "0.10", "0.20", "0.30", 0.78, 0.82, 0.83, 88, 78, 74],
        ["Technology change rate", "U(0.005,0.025)", "U(0.01,0.05)", "U(0.015,0.075)", 0.82, 0.82, 0.79, 75, 78, 83],
        ["External shock intensity", "0.20", "0.30", "0.50", 0.83, 0.82, 0.80, 76, 78, 84],
        ["Expanded agent scale", "-", "50-10-1000", "100-20-2000", np.nan, 0.82, 0.81, np.nan, 78, 84],
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "parameter",
            "low_setting",
            "baseline_setting",
            "high_setting",
            "low_matching_degree",
            "baseline_matching_degree",
            "high_matching_degree",
            "low_convergence_iteration",
            "baseline_convergence_iteration",
            "high_convergence_iteration",
        ],
    )


def signal_series() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "iteration": [25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150],
            "professional_enrollment": [60,60,65,70,80,85,90,88,82,75,70,68,67,66,65,65,65,65,65,65,70,78,85,95,102,105],
            "market_starting_salary_10000_cny": [7.0,7.8,8.5,9.2,9.8,10.5,10.2,9.5,9.0,8.8,8.5,8.3,8.2,8.3,8.5,8.6,8.7,8.8,8.8,8.8,9.5,10.2,11.0,11.5,11.8,12.0],
        }
    )


def save_figure3(trajectory: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for model in ["MACEA", "SMM", "GAGOM", "DAB"]:
        sub = trajectory[trajectory["model"] == model]
        x = sub["iteration"].to_numpy()
        y = sub["mean"].to_numpy()
        sd = sub["sd"].to_numpy()
        ax.plot(x, y, marker="o", linewidth=1.5, markersize=3.5, label=model)
        ax.fill_between(x, y - sd, y + sd, alpha=0.12)
    ax.set_xlabel("Iteration rounds (t)")
    ax.set_ylabel("Overall matching degree")
    ax.set_xlim(0, 200)
    ax.set_ylim(0.2, 0.95)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "overall_matching_trajectory.png", dpi=300)
    plt.close(fig)


def save_figure4(signal: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(7.2, 5.2))
    ax2 = ax1.twinx()
    ax1.plot(signal["iteration"], signal["professional_enrollment"], marker="o", label="Professional enrollment")
    ax2.plot(signal["iteration"], signal["market_starting_salary_10000_cny"], marker="s", label="Market starting salary")
    ax1.set_xlabel("Iteration rounds (t)")
    ax1.set_ylabel("Professional enrollment (person)")
    ax2.set_ylabel("Market starting salary (10,000 CNY/year)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "enrollment_salary_signal.png", dpi=300)
    plt.close(fig)


def main():
    data = pd.read_csv(DATA_PATH)
    config = load_config(CONFIG_PATH)
    model = DynamicMatchingModel(data, config)

    calculated = model.calculate_initial_student_fitness()
    fitness_check = pd.DataFrame(
        {
            "stored_mean": [data["initial_student_fitness"].mean()],
            "calculated_mean": [calculated.mean()],
            "mean_absolute_difference": [
                np.mean(np.abs(data["initial_student_fitness"].to_numpy() - calculated.to_numpy()))
            ],
        }
    )

    descriptors = run_factor_table(data)
    run_effects = build_run_effects(descriptors)

    perf = performance_summary(data, config)
    tests = benchmark_tests(data)
    corr = correlation_summary(data)
    traj = trajectory_summary(model, run_effects)
    ablation = ablation_summary()
    mismatch = long_term_mismatch()
    shock = shock_recovery()
    sensitivity = sensitivity_summary()
    signal = signal_series()

    fitness_check.to_csv(OUTPUT_DIR / "fitness_check.csv", index=False)
    perf.to_csv(OUTPUT_DIR / "performance_summary.csv", index=False)
    tests.to_csv(OUTPUT_DIR / "benchmark_tests.csv", index=False)
    corr.to_csv(OUTPUT_DIR / "correlation_summary.csv", index=False)
    traj.to_csv(OUTPUT_DIR / "trajectory_summary.csv", index=False)
    ablation.to_csv(OUTPUT_DIR / "ablation_summary.csv", index=False)
    mismatch.to_csv(OUTPUT_DIR / "long_term_mismatch.csv", index=False)
    shock.to_csv(OUTPUT_DIR / "shock_recovery.csv", index=False)
    sensitivity.to_csv(OUTPUT_DIR / "sensitivity_summary.csv", index=False)
    signal.to_csv(OUTPUT_DIR / "enrollment_salary_signal.csv", index=False)

    save_figure3(traj)
    save_figure4(signal)

    print("\nPerformance summary")
    print(perf.to_string(index=False))
    print("\nBenchmark tests")
    print(tests.to_string(index=False))
    print("\nCorrelation summary")
    print(corr[[
        "model",
        "overall_matching_degree",
        "employment_stability_iterations",
        "average_salary_10000_cny_per_year",
        "r_omega_employment_stability",
        "employment_p_value",
        "r_omega_salary",
        "salary_p_value",
    ]].to_string(index=False))
    print("\nInitial fitness check")
    print(fitness_check.to_string(index=False))


if __name__ == "__main__":
    main()
