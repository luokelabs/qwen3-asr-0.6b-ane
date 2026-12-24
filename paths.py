"""Where things live. Every path can be overridden with an environment variable.

ASR_SRC         source checkpoint: mlx-community/Qwen3-ASR-0.6B-8bit (decoder and embedding 8-bit, audio encoder unquantized)
FORGE_DIR       ANEMLL Forge checkout (Swift bridge to Core AI + LUT / GPTQ helpers), see scripts/setup.sh
ASR_WORK        scratch space: calibration audio, Hessians, quantized weights
BENCH_VOICE     ime/voice of a luoke-bench checkout (300-item test set, audio conversion, scorer)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _p(env, default):
    return Path(os.path.expanduser(os.environ.get(env, str(default)))).resolve()


SRC_MODEL = _p("ASR_SRC", ROOT / "models/Qwen3-ASR-0.6B-8bit")
FORGE = _p("FORGE_DIR", ROOT / "third_party/anemll-forge")
BRIDGE = FORGE / "coreai/swift_bridge"
FORGE_SCRIPTS = FORGE / "scripts"
WORK = _p("ASR_WORK", ROOT / "work")
BENCH_VOICE = _p("BENCH_VOICE", ROOT / "third_party/luoke-bench/ime/voice")


def coreai_cache_dirs():
    """Core AI's compiled-program cache, one folder per macOS build (e.g. 26A434/python)."""
    base = Path.home() / "Library/Caches/coreai-cache"
    return sorted(p for p in base.glob("*/*") if p.is_dir()) if base.exists() else []
