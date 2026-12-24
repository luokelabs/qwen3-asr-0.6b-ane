"""quant/decoder_gptq.py <hessians.pt> <out.safetensors> <bits> <name regex>: GPTQ of the text decoder, one 2^bits-entry table per 8 rows.

Matrix names: L<layer>.{q,k,v,o,g,u,dn} and head.{0..3} (the tied embedding in 4 row parts). export/decoder.py stores the result exactly."""
import sys, re, time, json, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from decoder_calib import deq, head_parts, MAT, NL
from paths import FORGE_SCRIPTS
sys.path.insert(0, str(FORGE_SCRIPTS))
from qwen3_lut_common import make_rounder, gptq
from safetensors.torch import save_file
hf, out, nb, pat = sys.argv[1:5]; nb = int(nb); torch.set_num_threads(8); H = torch.load(hf, mmap=True); res = {}; t0 = time.time(); S = {}
SAME = {"k": "q", "v": "q", "u": "g"}          # matrices that see the same input
M = [(f"L{i}.{a}", f"L{i}.{SAME.get(a, a)}", lambda i=i, m=m: deq(f"model.layers.{i}.{m}")) for i in range(NL) for a, m in MAT.items()] + [(f"head.{j}", "head", lambda j=j: head_parts()[j]) for j in range(4)]
for n, hn, w in M:
    if not re.fullmatch(pat, n): continue
    w = w(); r = make_rounder(w, ("group", 8, nb)); h = H[hn].float(); q = gptq(w, h, r); c = r.codebook; G = len(c); qq = q.reshape(G, -1); c = c.half().float().sort(1).values
    ix = torch.cat([torch.searchsorted((c[g:g + 1, 1:] + c[g:g + 1, :-1]) / 2, qq[g:g + 1].contiguous()) for g in range(G)]).reshape(q.shape).to(torch.uint8)
    wq = torch.gather(c, 1, ix.long().reshape(G, -1)).reshape(q.shape); d = wq - w; S.setdefault(re.sub(r"\d+", "", n), []).append(float(((d @ h) * d).sum() / ((w @ h) * w).sum()))
    res.update({n + ".lut": c.half(), n + ".idx": ix, n + ".s": torch.ones(len(q)).half()}); print(n, round(time.time() - t0), "s", flush=True)
save_file({k: v.contiguous() for k, v in res.items()}, out)
print(json.dumps({"saved": out, "bits": nb, "hessian-weighted SNR, dB": {k: round(-10 * float(np.log10(np.mean(v))), 1) for k, v in S.items()}, "secs": round(time.time() - t0)}))
