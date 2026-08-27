# Vocational Education–Industry Dynamic Matching

This folder contains a parameterized multi-agent simulation dataset and the Python code used to analyze the enterprise–school–student matching system.

## Files

- `vocational_matching_microdata.csv` — 30 independent populations, 1,000 students per population.
- `model_config.json` — agent counts, initialization ranges, fitness weights, update rates, stopping settings, and shock settings.
- `macea_model.py` — fitness functions, update rules, normalization, robustness calculation, and dynamic model class.
- `run_analysis.py` — model evaluation, benchmark tests, correlation analysis, ablation summaries, sensitivity summaries, and figures.
- `build_population.py` — creates a fresh population file from the configured distributions.
- `outputs/` — numerical summaries and figures created by `run_analysis.py`.

## Environment

Python 3.9 or later is recommended.

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_analysis.py
```

The script writes all numerical summaries to `outputs/` and prints the main statistics to the terminal.

## Main settings

- Enterprises: 50
- Schools: 10
- Students per run: 1,000
- Job categories: 8
- Majors: 12
- Skill dimensions: 10
- Independent runs: 30
- Seeds: 42–71
- Maximum iterations: 200
- Relative tolerance: 1e-4
- External shock: iteration 100, intensity 0.30
- Student fitness weights: 0.40, 0.40, 0.20
- Enterprise fitness weights: 0.70, 0.30
- School fitness weights: 0.50, 0.30, 0.20

The ten skill dimensions use a common 0–1 scale. Salary is stored in CNY per year.
