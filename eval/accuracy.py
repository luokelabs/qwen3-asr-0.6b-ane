"""eval/accuracy.py <model dir> <set>... [--out dir] [--limit n] [--decoder cai_d6k8n] [--encoder path]: whole recordings on this Mac's ANE.

sets: bench    the 300 luoke-bench items (AISHELL 150, Common Voice 100, ASCEND 50), scripts/setup.sh --bench
      dev, check   data/zh_sets.py        foreign   the 525 FLEURS test clips, 7 languages, data/fleurs.py
Chinese: mixed error rate of luoke-bench's scorer, after converting hypothesis and reference to Simplified characters (the
model writes Traditional ones now and then). Foreign: word errors (characters for Japanese and Korean), language given."""
import argparse, json, os, re, subprocess, sys, unicodedata, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "data")]
from paths import BENCH_VOICE
sys.path.insert(0, str(BENCH_VOICE))
import clips
from asr_ane import AneASR
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("sets", nargs="+"); ap.add_argument("--out", default="logs"); ap.add_argument("--limit", type=int)
ap.add_argument("--decoder", default="cai_d6k8n"); ap.add_argument("--encoder"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)


def rows(s):
    if s == "foreign": yield from ({**r, "part": r["lang"]} for r in clips.foreign_clips("test"))
    elif s == "bench":
        import common; common.tool = lambda: "afconvert"
        for p in ("aishell", "cv", "ascend"):
            for r in common.read_set(p): yield dict(part=p, id=r["id"], ref=r["ref"], lang="Chinese", pcm=np.frombuffer(common.to_pcm(common.audio_path(p, r["id"])), "<i2"))
    else: yield from ({**r, "ref": r["text"]} for r in clips.zh_clips(s))


def simplified(t):
    o = subprocess.run(["swift", str(R / "eval/simplify.swift")], input="\n".join(x.replace("\n", " ") for x in t) + "\n", capture_output=True, text=True, check=True).stdout.split("\n"); return o[:len(t)]


def words(s, chars):
    s = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in unicodedata.normalize("NFKC", s).lower()); return list(s.replace(" ", "")) if chars else s.split()


def distance(x, y):
    p = list(range(len(y) + 1))
    for i, u in enumerate(x, 1):
        q = [i]
        for j, v in enumerate(y, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (u != v)))
        p = q
    return p[-1]


asr = AneASR(a.model, decs=(a.decoder,), enc=a.encoder)
for s in a.sets:
    res = []
    for r in rows(s):
        if a.limit and len(res) >= a.limit: break
        asr.prev, asr.enc_cache = None, {}; t = asr.transcribe(r["pcm"].astype(np.float32) / 32768, language=r["lang"])
        res.append({**{k: r[k] for k in ("part", "id", "ref")}, "text": t["text"], "ms": t["ms"], "loop": bool(re.search(r"(.{1,12}?)\1{9,}", t["text"]))})
    if s == "foreign":
        for r in res: c = r["part"] in ("Japanese", "Korean"); x = words(r["ref"], c); r.update(errors=distance(x, words(r["text"], c)), n=len(x))
    else:
        import run_voice
        for r, h, g in zip(res, simplified([r["text"] for r in res]), simplified([r["ref"] for r in res])): q = run_voice.score_text(g, h); r.update(errors=q["errors"], n=q["n"])
    acc = lambda v: round(100 - 100 * sum(r["errors"] for r in v) / sum(r["n"] for r in v), 2); parts = sorted({r["part"] for r in res})
    print(json.dumps({"set": s, "clips": len(res), "accuracy": acc(res), **{p: acc([r for r in res if r["part"] == p]) for p in parts}, "errors": sum(r["errors"] for r in res),
                      "loops": sum(r["loop"] for r in res), "p50_ms": float(np.median([r["ms"] for r in res]))}, ensure_ascii=False), flush=True)
    Path(a.out, f"{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res))
