"""FLEURS dev, 7 languages -> disjoint calibration (302) and test (525) clips, split by sentence id for all languages at once.
Writes work/fleurs/clips.json and work/fleurs/audio/<id>.npy (int16, 16 kHz). Needs data/fetch.sh first."""
import tarfile, csv, json, os, io, hashlib, sys, numpy as np
from pathlib import Path
from scipy.io import wavfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import WORK
RAW, O = WORK / "raw", WORK / "fleurs"; (O / "audio").mkdir(parents=True, exist_ok=True); csv.field_size_limit(10 ** 7); out = {"calib": [], "test": []}
NAME = dict(en_us="English", ja_jp="Japanese", ko_kr="Korean", fr_fr="French", de_de="German", es_419="Spanish", it_it="Italian")
for l, nm in NAME.items():
    rows = list(csv.reader(open(RAW / f"{l}.tsv", encoding="utf-8", newline=""), delimiter="\t", quoting=csv.QUOTE_NONE)); one = {}
    for r in sorted(rows, key=lambda r: hashlib.sha1((l + r[1]).encode()).hexdigest()): one.setdefault(r[0], r)     # one recording per sentence
    s = {"calib": [], "test": []}
    for i, r in one.items():
        if int(r[5]) <= 20 * 16000: s["calib" if int(hashlib.sha1(("s" + i).encode()).hexdigest(), 16) % 5 < 2 else "test"].append(r)
    pick = {r[1]: (k, r) for k, n in (("calib", 45), ("test", 75)) for r in s[k][:n]}
    with tarfile.open(RAW / f"{l}.tar.gz", "r|gz") as t:
        for m in t:
            b = os.path.basename(m.name)
            if not m.isfile() or b not in pick: continue
            k, r = pick[b]; sr, x = wavfile.read(io.BytesIO(t.extractfile(m).read())); assert sr == 16000 and x.ndim == 1, (sr, x.shape)
            x = x if x.dtype == np.int16 else (np.clip(x, -1, 1) * 32767).astype(np.int16); i = f"{l}_{r[0]}"; np.save(O / f"audio/{i}.npy", x)
            out[k].append(dict(id=i, lang=nm, ref=r[3], raw=r[2], secs=round(len(x) / 16000, 2)))
    print(nm, {k: sum(o["lang"] == nm for o in v) for k, v in out.items()}, flush=True)
assert not {o["id"].rsplit("_", 1)[1] for o in out["calib"]} & {o["id"].rsplit("_", 1)[1] for o in out["test"]}
json.dump(out, open(O / "clips.json", "w"), ensure_ascii=False)
