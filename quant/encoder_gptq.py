"""quant/encoder_gptq.py <spec> <out.npz>: sequential GPTQ of the audio encoder, for export/encoder.py (QUANT=).

spec: default,regex:format,...     g4 / g6   GPTQ, one 16- / 64-entry table per 8 rows      k8   k-means, 256 entries per 16 rows
  released x6:  g6,out_proj:k8,^proj:k8,conv_out:k8,layers\\.[0-5]\\.:g4       plain 8-bit (used while calibrating the decoder):  k8
The two larger front-end convolutions are always k8; the first one is small and stays fp16.
Calibration: the 8 s windows of work/zh/calib (Chinese) and 2/3 of the foreign FLEURS calibration clips. The other third and
work/zh/dev measure the output error. Finished matrices feed the next layer's inputs (sequential GPTQ)."""
import sys, os, json, math, time, re, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SRC_MODEL, FORGE_SCRIPTS, WORK
sys.path.insert(0, str(FORGE_SCRIPTS)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from qwen3_lut_common import make_rounder, gptq
from safetensors import safe_open
from clips import zh_clips, foreign_clips
torch.set_grad_enabled(False); torch.set_num_threads(8); D, NH, NL = 896, 14, 18


class Half(dict):   # stored as half, handed out as float
    def __getitem__(s, k): return dict.__getitem__(s, k).float()
    def get(s, k, d=None): return s[k] if k in s else d


f = safe_open(str(SRC_MODEL / "model.safetensors"), "pt"); W = Half({k[12:]: f.get_tensor(k).half() for k in f.keys() if k.startswith("audio_tower.")})


def windows(name, clips):
    """Log-mel windows [N, 128, 800] and their valid token counts, cached in work/."""
    p = WORK / f"windows_{name}.npz"
    if not p.exists():
        from transformers import WhisperFeatureExtractor
        fe = WhisperFeatureExtractor.from_pretrained(str(SRC_MODEL)); M, V, G = [], [], []
        for r in clips():
            m = fe(r["pcm"].astype(np.float32) / 32768, sampling_rate=16000, return_attention_mask=True, truncation=False, padding=True, return_tensors="np")
            mel = m["input_features"][0][:, :int(m["attention_mask"][0].sum())]
            for s in range(0, mel.shape[1], 800):
                c = mel[:, s:s + 800]; L = c.shape[1]
                if L < 100: break
                q = L % 100
                for _ in range(3): q = (q - 1) // 2 + 1
                V.append(L // 100 * 13 + (q if L % 100 else 0)); z = np.zeros((128, 800), np.float32); z[:, :L] = c; M.append(z); G.append(r["lang"])
        np.savez(p, mel=np.stack(M).astype(np.float16), v=V, lang=G)
    d = np.load(p); return torch.from_numpy(d["mel"]).float(), torch.from_numpy(d["v"]), d["lang"]


def every(it, n):    # about n clips, evenly spread
    it = list(it); return it[::max(1, len(it) // n)]


gelu = lambda x: x * torch.sigmoid(1.5957691216057308 * (x + 0.044715 * x * x * x))
def front(mel):
    o = []
    for z in mel.split(16):
        n = len(z); x = z.reshape(n, 128, 8, 100).permute(0, 2, 1, 3).reshape(n * 8, 1, 128, 100)
        for i in (1, 2, 3): x = gelu(F.conv2d(x, W[f"conv2d{i}.weight"].permute(0, 3, 1, 2), W[f"conv2d{i}.bias"], 2, 1))
        b, c, ff, t = x.shape; o.append(x.permute(0, 3, 1, 2).reshape(n, 8 * t, c * ff).half())
    return torch.cat(o)


inv = torch.exp(-math.log(1e4) / (D // 2 - 1) * torch.arange(D // 2).float()); tt = torch.arange(13).float()[:, None] * inv
POS = torch.cat([tt.sin(), tt.cos()], 1).repeat(8, 1)
ln = lambda x, p: F.layer_norm(x, (D,), W[p + ".weight"], W[p + ".bias"], 1e-5)


def forward(x, v, Q, hook=None):
    """x: front() output [N, 104, C*F]; hook(names, inputs) is called before the matrices are used (and quantizes them)."""
    f = lambda n: Q[n] if n in Q else W[n + ".weight"]; L = lambda h, n: h @ f(n).T + W.get(n + ".bias", 0.); hk = hook or (lambda *a: None)
    km = torch.where(torch.arange(104)[None] < v[:, None], 0., -3e4)[:, None, None]
    B = lambda fn, *xs: torch.cat([fn(*z) for z in zip(*(t.split(16) for t in xs))])
    hk(["conv_out"], x); x = B(lambda a: L(a.float(), "conv_out"), x) + POS
    for l in range(NL):
        p = f"layers.{l}."; a = p + "self_attn."; h = ln(x, a[:-1] + "_layer_norm"); hk([a + "q_proj", a + "k_proj", a + "v_proj"], h)
        def att(h, m):
            q, k, vv = (L(h, a + n).view(len(h), 104, NH, 64).transpose(1, 2) for n in ("q_proj", "k_proj", "v_proj"))
            return (torch.softmax(q @ k.transpose(-1, -2) / 8 + m, -1) @ vv).transpose(1, 2).reshape(len(h), 104, D)
        h = B(att, h, km); hk([a + "out_proj"], h); x = x + L(h, a + "out_proj")
        h = ln(x, p + "final_layer_norm"); hk([p + "fc1"], h); h = B(lambda z: gelu(L(z, p + "fc1")).half(), h)
        hk([p + "fc2"], h); x = x + B(lambda z: L(z.float(), p + "fc2"), h); del h
    x = ln(x, "ln_post"); hk(["proj1"], x); x = gelu(L(x, "proj1")); hk(["proj2"], x); return L(x, "proj2")


def km8(w):
    """1-D k-means (Lloyd on sorted values), 256 centres per 16 rows; returns fp16 values."""
    o = w.half().numpy().copy(); n = 256
    for r in range(0, len(o), 16):
        y = o[r:r + 16].reshape(-1).astype(np.float64); sy = np.sort(y); cs = np.concatenate([[0], np.cumsum(sy)])
        c = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sy)), sy) * .5 + np.linspace(sy[0], sy[-1], n) * .5
        for _ in range(40):
            e = np.concatenate([[0], np.searchsorted(sy, (c[1:] + c[:-1]) / 2), [len(sy)]]); k = np.diff(e)
            c = np.sort(np.where(k > 0, (cs[e[1:]] - cs[e[:-1]]) / np.maximum(k, 1), c))
        o[r:r + 16] = c.astype(np.float16)[np.searchsorted((c[1:] + c[:-1]) / 2, y)].reshape(o[r:r + 16].shape)
    return torch.from_numpy(o)


def fmt_of(spec, n):
    d, *rs = spec.split(",")
    for r in rs:
        a, b = r.rsplit(":", 1)
        if re.search(a, n): return b
    return d


def quantize(spec, x, v):
    Q = Half(); val = torch.arange(104)[None] < v[:, None]
    def hook(ns, h):
        H = None
        for n in ns:
            w = W[n + ".weight"]; k = fmt_of(spec, n)
            if k == "k8": Q[n] = km8(w); continue
            if H is None:
                H = 0
                for hh, vv in zip(h.split(48), val.split(48)): X = hh[vv].float(); H = H + X.T @ X
                H = H / int(val.sum())
            Q[n] = gptq(w, H, make_rounder(w, ("group", 8, int(k[1])))).half()
        print(ns[0], round(time.time() - t0), "s", flush=True)
    forward(x, v, Q, hook); return Q


def err(Q, x, v, ref):
    y = forward(x, v, Q); val = (torch.arange(104)[None] < v[:, None])[..., None]
    r = ((y - ref) * val).norm(dim=(1, 2)) / (ref * val).norm(dim=(1, 2)); return round(float(r.mean()) * 100, 2), round(float(r.max()) * 100, 2)


if __name__ == "__main__":
    spec, out = sys.argv[1:3]; t0 = time.time()
    if spec == "k8": Q = Half({n[:-7]: km8(W[n]) for n in W if n.endswith(".weight") and W[n].ndim == 2})
    else:
        X, V = [], []
        for m, v, _ in (windows("zh_calib", lambda: zh_clips("calib")), windows("fl_train", lambda: (r for i, r in enumerate(foreign_clips("calib")) if i % 3))): X.append(front(m)); V.append(v)
        x, v = torch.cat(X), torch.cat(V); print("windows", len(v), "tokens", int(v.sum()), flush=True); Q = quantize(spec, x, v); del x, X
    np.savez(out, **{n + ".weight": dict.__getitem__(Q, n).numpy() for n in Q}, **{f"conv2d{i}.weight": km8(W[f"conv2d{i}.weight"]).numpy() for i in (2, 3)})
    md, vd, _ = windows("zh_dev", lambda: every(zh_clips("dev"), 90)); mh, vh, lg = windows("fl_hold", lambda: (r for i, r in enumerate(foreign_clips("calib")) if i % 3 == 0)); ja = torch.from_numpy(lg == "Japanese")
    ix = torch.where(~ja)[0][::2]; E = {}
    for n, m, v in (("zh", md[::2], vd[::2]), ("ja", mh[ja], vh[ja]), ("other", mh[ix], vh[ix])): x = front(m); E[n] = err(Q, x, v, forward(x, v, {}))
    print(json.dumps({"saved": out, "spec": spec, "output error %, mean and worst window": E, "secs": round(time.time() - t0)}))
