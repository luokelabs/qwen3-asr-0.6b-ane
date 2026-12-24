"""Chinese and code-switched sets from Common Voice 17 zh-CN dev and ASCEND validation. Needs data/fetch.sh and luoke-bench.

work/zh/calib   256 CV + 88 ASCEND    decoder and encoder calibration
work/zh/dev     400 CV + 89 ASCEND    used to choose between quantization variants
work/zh/check   1500 CV               fresh sentences, no calibration speakers, at most 6 per speaker

Sentences of the 300-item luoke-bench test set are left out everywhere. CV calib and dev have one clip per speaker and share
no speaker; ASCEND calib and dev do share speakers (its validation split has only a few)."""
import csv, json, os, random, sys, tarfile, tempfile, unicodedata, wave
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK, BENCH_VOICE
sys.path.insert(0, str(BENCH_VOICE)); import common
common.tool = lambda: "afconvert"; csv.field_size_limit(10 ** 7); RAW = WORK / "raw"
norm = lambda s: "".join(c for c in unicodedata.normalize("NFKC", s).lower() if unicodedata.category(c)[0] in "LN")
cjk = lambda c: "㐀" <= c <= "鿿"
test = {norm(r["ref"]) for p in ("aishell", "cv", "ascend") for r in common.read_set(p)}; out = {"calib": [], "dev": [], "check": []}


def pcm(b, suffix):
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "in" + suffix); open(p, "wb").write(b); return common.to_pcm(p)


def put(split, rid, b, text, part):
    d = WORK / "zh" / split; d.mkdir(parents=True, exist_ok=True)
    with wave.open(str(d / f"{rid}.wav"), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b)
    out[split].append({"id": rid, "text": text, "part": part, "secs": round(len(b) / 32000, 2)})


rows = list(csv.DictReader(open(RAW / "cv.tsv", encoding="utf-8", newline=""), delimiter="\t", quoting=csv.QUOTE_NONE))
def good(r):
    L = [c for c in r["sentence"].strip() if unicodedata.category(c)[0] in "LN"]
    return bool(L) and all(map(cjk, L)) and 6 <= len(L) <= 30 and int(r.get("down_votes") or 0) == 0 and int(r.get("up_votes") or 0) >= 2 and norm(r["sentence"]) not in test


# Common Voice: calib and dev, one clip per speaker
rng = random.Random(20261223); by, seen, pick = {}, set(), {}
for r in filter(good, rows): by.setdefault(r["client_id"], []).append(r)
speakers = sorted(by); rng.shuffle(speakers)
for i, c in enumerate(speakers[:656]):
    o = sorted(by[c], key=lambda x: x["path"]); rng.shuffle(o); r = next((x for x in o if norm(x["sentence"]) not in seen), None)
    if r: seen.add(norm(r["sentence"])); pick[r["path"]] = ("calib" if i < 256 else "dev", f"cv{i:04d}", r["sentence"].strip())
# ASCEND: sentences that mix Chinese and English
ok = {}; f = RAW / "ascend.parquet"
for r in pq.read_table(f, columns=["id", "transcription", "duration", "language"]).to_pylist():
    s = r["transcription"]
    if r["language"] != "mixed" or not 1.5 <= r["duration"] <= 12 or any(c in s for c in "[]<>{}()#*") or not any(map(cjk, s)) or not any("a" <= c.lower() <= "z" for c in s): continue
    if norm(s) not in test and norm(s) not in seen: seen.add(norm(s)); ok[r["id"]] = r
ks = sorted(ok); rng.shuffle(ks); n = min(150, len(ks) - min(128, len(ks) // 2)); split = {k: ("dev" if j < n else "calib") for j, k in enumerate(ks[:n + 128])}
for r in pq.read_table(f, columns=["id", "audio"]).to_pylist():
    if r["id"] in split: put(split[r["id"]], "as" + r["id"].replace("/", "_"), pcm(r["audio"]["bytes"], os.path.splitext(r["audio"].get("path") or "x.wav")[1] or ".wav"), ok[r["id"]]["transcription"].strip(), "ascend")
# Common Voice again: the check set
rng = random.Random(77); used = test | seen; cal = {norm(t) for s, _, t in pick.values() if s == "calib"} | {norm(ok[k]["transcription"]) for k, s in split.items() if s == "calib"}
spk = {r["client_id"] for r in rows if norm(r["sentence"]) in cal}; by = {}
for r in rows:
    if r["client_id"] in spk or not good(r) or norm(r["sentence"]) in used: continue
    used.add(norm(r["sentence"])); by.setdefault(r["client_id"], []).append(r)
pool = []
for c in sorted(by): rng.shuffle(by[c]); pool += by[c][:6]
rng.shuffle(pool); pick.update({r["path"]: ("check", f"b{i:04d}", r["sentence"].strip()) for i, r in enumerate(pool[:1500])})
with tarfile.open(RAW / "cv.tar", "r|") as tf:
    for m in tf:
        b = os.path.basename(m.name)
        if m.isfile() and b in pick: s, i, t = pick[b]; put(s, i, pcm(tf.extractfile(m).read(), ".mp3"), t, "cv")
for s, v in out.items():
    v.sort(key=lambda x: x["id"]); (WORK / "zh" / s / "clips.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in v))
    print(s, {p: sum(x["part"] == p for x in v) for p in ("cv", "ascend")}, round(sum(x["secs"] for x in v)), "s")
