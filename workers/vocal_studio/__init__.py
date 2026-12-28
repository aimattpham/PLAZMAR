"""AETHER DAW 3 — Personal AI Vocal Studio package.

Runs 100% locally and offline on Apple Silicon (M3 Max 128 GB unified memory).
Seed-VC (GPLv3) is strictly isolated out-of-process via seed_vc_subprocess.py.
"""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = WORKSPACE_ROOT / "data" / "vocal_studio"
PROFILES_DIR = DATA_ROOT / "profiles"
CACHE_DIR = DATA_ROOT / "cache" / "renders"
TMP_DIR = DATA_ROOT / "tmp"
SESSIONS_DIR = DATA_ROOT / "sessions"
CURRICULUM_DIR = DATA_ROOT / "curriculum"
PREFS_FILE = DATA_ROOT / "preferences.json"

for _d in (PROFILES_DIR, CACHE_DIR, TMP_DIR, SESSIONS_DIR, CURRICULUM_DIR):
    _d.mkdir(parents=True, exist_ok=True)
