"""The prepared recordings (data/zh_sets.py, data/fleurs.py) as dicts: id, lang, text, pcm (int16, 16 kHz)."""
import sys, json, wave, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK


def wav(p):
    with wave.open(str(p)) as w: return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def zh_clips(split):       # calib | dev | check
    for r in map(json.loads, open(WORK / f"zh/{split}/clips.jsonl")): yield {"lang": "Chinese", **r, "pcm": wav(WORK / f"zh/{split}/{r['id']}.wav")}


def foreign_clips(split):  # calib | test
    for r in json.load(open(WORK / "fleurs/clips.json"))[split]: yield {**r, "pcm": np.load(WORK / f"fleurs/audio/{r['id']}.npy")}
