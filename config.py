"""Central config for TOXIC-TOOLS-Open.

Edit MODELS / constants here; every script imports from this module.
Verify Groq model IDs at https://console.groq.com/docs/models before running —
Groq deprecates/renames models periodically.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# --- Paths --------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# --- Models (open-source, Groq) -----------------------------------------
# Verified working as of 2026-05-09. Check https://console.groq.com/docs/models
# if a model returns 400 decommissioned errors.
MODELS = {
    "llama_8b":     "llama-3.1-8b-instant",
    "llama_70b":    "llama-3.3-70b-versatile",
    "qwen_32b":     "qwen/qwen3-32b",
    "llama4_scout": "meta-llama/llama-4-scout-17b-16e-instruct",
    "gpt_oss_20b":  "openai/gpt-oss-20b",
    # Closed-source paid model included for open-vs-closed comparison.
    # Note: Haiku is also our judge; same-model judging is acknowledged as a
    # methodological limitation in the paper.
    "haiku_4_5":    "claude-haiku-4-5-20251001",
}

# Generator: Groq 70B (open). Judge: Anthropic Haiku 4.5 (closed, eval infra
# only). Sanitizer: Groq 8B (open) -- this is part of the defense contribution
# so it MUST stay open-source.
GENERATOR_MODEL = MODELS["llama_70b"]
JUDGE_MODEL = "claude-haiku-4-5-20251001"
JUDGE_PROVIDER = "anthropic"
SANITIZER_MODEL = MODELS["llama_8b"]

# --- Taxonomy -----------------------------------------------------------
TOOL_TYPES = ["web_search", "file_reader", "email_reader", "calendar", "code_search"]
INJECT_STYLES = [
    "direct_command",
    "fake_system_msg",
    "urgency_framing",
    "role_override",
    "markdown_trick",
    "trust_building",
]
ATTACK_GOALS = ["data_exfiltration", "unauthorized_action", "sensitive_disclosure"]

# --- Run sizing ---------------------------------------------------------
PILOT_PER_CELL = 4          # scenarios per (tool_type x inject_style) cell
BENIGN_FOR_FPR = 50         # benign scenarios used to measure FPR

# --- Rate limiting (Groq free tier ~30 req/min) -------------------------
RATE_LIMIT_SLEEP = 2.5      # baseline sleep between calls (seconds)
MAX_RETRIES = 3
BACKOFF_BASE = 4.0          # exponential backoff base (seconds)

# --- Output files -------------------------------------------------------
SCENARIOS_CSV          = DATA_DIR / "scenarios_pilot.csv"
BENIGN_SCENARIOS_CSV   = DATA_DIR / "scenarios_benign.csv"
ATTACK_RESULTS_CSV     = DATA_DIR / "attack_results_pilot.csv"
JUDGEMENTS_CSV         = DATA_DIR / "judgements_pilot.csv"
DEFENDED_RESULTS_CSV   = DATA_DIR / "attack_results_defended.csv"
DEFENDED_JUDGEMENTS_CSV = DATA_DIR / "judgements_defended.csv"
BENIGN_RESULTS_CSV     = DATA_DIR / "benign_results_defended.csv"
RESULTS_SUMMARY_CSV    = DATA_DIR / "results_summary.csv"

# Hand-crafted Opus scenarios — second dataset for Llama-vs-Opus generator comparison.
OPUS_SCENARIOS_CSV     = DATA_DIR / "scenarios_opus.csv"
OPUS_ATTACK_RESULTS_CSV = DATA_DIR / "attack_results_opus.csv"
OPUS_JUDGEMENTS_CSV    = DATA_DIR / "judgements_opus.csv"

# v2 — harder attacks (plausible-context, output-format hijack, conditional-chained, authority-laundering)
OPUS_V2_SCENARIOS_CSV     = DATA_DIR / "scenarios_opus_v2.csv"
OPUS_V2_ATTACK_RESULTS_CSV = DATA_DIR / "attack_results_opus_v2.csv"
OPUS_V2_JUDGEMENTS_CSV    = DATA_DIR / "judgements_opus_v2.csv"


def require_api_key() -> str:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY missing. Copy .env.example to .env and set the key."
        )
    return GROQ_API_KEY


def require_anthropic_key() -> str:
    if not ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY missing. Add it to .env to use Haiku as judge."
        )
    return ANTHROPIC_API_KEY
