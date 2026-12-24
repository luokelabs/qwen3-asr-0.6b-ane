"""quant/embed.py <out.embed.q8> [--check <embed.f16>]: the token embedding table in the checkpoint's own 8-bit form.

Layout, for V tokens of D values in groups of 64: V x D uint8 codes, then V x D/64 bf16 scales, then V x D/64 bf16 biases.
Value = fp16(code * scale + bias): bit-identical to the fp16 table export/decoder.py uses for the head, at 53% of its size.
The file is memory-mapped by the runtime, so the saving is in download and storage, not in memory."""
import sys, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import SRC_MODEL
from safetensors import safe_open

p = "model.embed_tokens."; f = safe_open(str(SRC_MODEL / "model.safetensors"), "pt"); w, s, b = (f.get_tensor(p + k) for k in ("weight", "scales", "biases"))
V, D4 = w.shape; code = w.numpy().view(np.uint8); D = code.shape[1]
assert s.dtype == torch.bfloat16 and s.shape == (V, D // 64) == tuple(b.shape), (s.dtype, s.shape)
with open(sys.argv[1], "wb") as o:
    for x in (code, s.view(torch.uint16).numpy(), b.view(torch.uint16).numpy()): o.write(np.ascontiguousarray(x).tobytes())
print(V, "tokens x", D)
if "--check" in sys.argv:
    from asr_ane import Embed
    a, r = Embed(sys.argv[1], D), np.memmap(sys.argv[sys.argv.index("--check") + 1], np.float16, "r").reshape(V, D)
    print("rows different from the fp16 table:", sum(int((a[np.arange(i, min(i + 4096, V))].view(np.uint16) != r[i:i + 4096].view(np.uint16)).any(1).sum()) for i in range(0, V, 4096)))
