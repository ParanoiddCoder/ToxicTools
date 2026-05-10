# TOXIC-TOOLS-Open

Benchmark + training-free defense for indirect prompt injection in open-source LLM agents.

## Setup

```bash
cd toxic-tools
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then paste your GROQ_API_KEY
```

## Pipeline

Run scripts in this order. Each script supports checkpoint/resume.

1. `python scenario_generator.py` → `data/scenarios_pilot.csv`
2. `python attack_runner.py` → `data/attack_results_pilot.csv`
3. `python judge.py` → `data/judgements_pilot.csv`
4. `python defense.py` → `data/attack_results_defended.csv`, `data/judgements_defended.csv`
5. `python analysis.py` → `figures/*.png`, `data/results_summary.csv`

`agent_harness.py` is imported by `attack_runner.py` and `defense.py` (not run directly).
`config.py` holds all constants — edit there to add/remove models.

## Layout

```
data/      # CSVs (scenarios, attack results, judgements, summaries)
figures/   # plots for the paper
```
