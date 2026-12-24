"""Decoder calibration for GPTQ: real prompts through an fp32 CPU replica of the text decoder.

    quant/decoder_calib.py prompts <asr dir> <out.pt>       work/zh/calib + foreign FLEURS clips; every 3rd clip as an app sends
                                                            it with a hot-word list and automatic language
    quant/decoder_calib.py hessians <prompts.pt> <out.pt>   H = all rows + the rows that predict text, weighted equally
    quant/decoder_calib.py sim <prompts.pt> <QX> <KEEP8>    KL to the 8-bit source on text rows (QX and KEEP8 as export/decoder.py)

<asr dir>: a model directory with an 8-bit encoder and the INT8 decoder (scripts/build.sh builds it). The Chinese clips are
labelled with that model's own transcripts, the foreign ones with the FLEURS text."""
import sys, os, re, json, random, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from paths import SRC_MODEL
from safetensors.torch import load_file
torch.set_grad_enabled(False); torch.set_num_threads(6)
md = str(SRC_MODEL); cfg = json.load(open(f"{md}/config.json"))["thinker_config"]; tc = cfg["text_config"]
D, NH, NKV, HD, NL, EPS = (tc[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers", "rms_norm_eps"))
SD = {k: v for k, v in load_file(f"{md}/model.safetensors").items() if not k.startswith("audio_tower")}
MAT = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj", "g": "mlp.gate_proj", "u": "mlp.up_proj", "dn": "mlp.down_proj"}


def deq(p):      # MLX affine 8-bit -> float
    w = SD[p + ".weight"].numpy().view(np.uint8).astype(np.float32); s = SD[p + ".scales"].float().numpy(); b = SD[p + ".biases"].float().numpy(); o, i = w.shape
    return torch.from_numpy((w.reshape(o, -1, i // s.shape[1]) * s[..., None] + b[..., None]).reshape(o, i)).half().float()


def head_parts(): return [w.contiguous() for w in deq("model.embed_tokens").chunk(4, 0)]
def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
def int8(w): s = (w.abs().amax(1, keepdim=True) / 127).half().float().clamp_min(2 ** -24); return (w / s).round().clamp(-127, 127) * s
inv = 1e6 ** (-torch.arange(0, HD, 2).float() / HD)


def layer(i, W, x, acc=None):
    """One decoder layer on a whole sequence [T, D]; acc(name, input) sees the input of every matrix group."""
    p = f"model.layers.{i}."; g = lambda k: SD[p + k].float(); T = len(x); h = rms(x, g("input_layernorm.weight")); acc = acc or (lambda *a: None)
    acc("q", h)
    q = rms((h @ W["q"].T).reshape(T, NH, HD), g("self_attn.q_norm.weight")); k = rms((h @ W["k"].T).reshape(T, NKV, HD), g("self_attn.k_norm.weight")); v = (h @ W["v"].T).reshape(T, NKV, HD)
    a = torch.outer(torch.arange(T).float(), inv); c, s = torch.cat([a, a], -1).cos()[:, None], torch.cat([a, a], -1).sin()[:, None]
    rope = lambda t: t * c + torch.cat([-t[..., HD // 2:], t[..., :HD // 2]], -1) * s; r = NH // NKV
    o = F.scaled_dot_product_attention(rope(q).transpose(0, 1), rope(k).transpose(0, 1).repeat_interleave(r, 0), v.transpose(0, 1).repeat_interleave(r, 0), is_causal=True).transpose(0, 1).reshape(T, NH * HD)
    acc("o", o); x = x + o @ W["o"].T; h = rms(x, g("post_attention_layernorm.weight")); acc("g", h)
    m = F.silu(h @ W["g"].T) * (h @ W["u"].T); acc("dn", m)
    return x + m @ W["dn"].T


FP = lambda i: {a: deq(f"model.layers.{i}.{m}") for a, m in MAT.items()}
# hot words for the calibration prompts; none of them is in a test list
TERMS = "Kotlin,Linux,Nvidia,Stripe,Shopify,GitHub,Docker,MongoDB,RabbitMQ,Pinecone,LangChain,Gemini,Slack,Trello,Asana,Zoom,Airtable,Ollama,Swift,PyTorch,小米,飞书,钉钉,抖音,哔哩哔哩,张伟,李娜,王芳,上海,深圳".split(",")


def prompts(asr_dir, out):
    from asr_ane import AneASR
    from clips import zh_clips, foreign_clips
    m = AneASR(asr_dir, decs=("cai_i8",), enc=f"{asr_dir}/k8.aimodel"); m.reuse = False
    E = deq("model.embed_tokens"); end = m.tok.convert_tokens_to_ids("<|im_end|>"); X, T = [], []; random.seed(5); rows = []
    for r in zh_clips("calib"): rows.append(("Chinese", m.transcribe(r["pcm"].astype(np.float32) / 32768)["text"], r["pcm"]))
    rows += [(r["lang"], r["raw"], r["pcm"]) for r in foreign_clips("calib")]
    for i, (lang, text, pcm) in enumerate(rows):
        af = m.encode(pcm.astype(np.float32) / 32768); auto = i % 3 == 0; c = "Terms: " + ", ".join(random.sample(TERMS, random.randint(6, 24))) if auto else ""
        txt = m.tok.encode((f"language {lang}<asr_text>" if auto else "") + text, add_special_tokens=False) + [end]
        ids = np.concatenate([m.prompt(af.shape[0], "" if auto else lang, c), txt])
        x = E[ids].clone(); x[np.where(ids == cfg["audio_token_id"])[0]] = torch.from_numpy(af.astype(np.float32)); X.append(x); T.append(torch.tensor(txt))
    torch.save({"X": X, "T": T}, out); print(len(X), "prompts", sum(map(len, X)), "rows", sum(map(len, T)), "text rows")


def hessians(src, out):
    d = torch.load(src); X, n = d["X"], [len(t) for t in d["T"]]; NA, NT = sum(map(len, X)), sum(n); Ha, Ht = {}, {}; t0 = time.time()
    def add(name, x, m): t = x[-m - 1:-1]; Ha[name] = Ha.get(name, 0) + x.T @ x / NA; Ht[name] = Ht.get(name, 0) + t.T @ t / NT
    for i in range(NL):
        W = FP(i); X = [layer(i, W, x, lambda k, v, m=m: add(f"L{i}.{k}", v, m)) for x, m in zip(X, n)]
        for k in ("q", "o", "g", "dn"):       # equal weight: every row, and only the rows whose output is text
            a, t = Ha.pop(f"L{i}.{k}"), Ht.pop(f"L{i}.{k}"); Ha[f"L{i}.{k}"] = a / a.diag().mean() + t / t.diag().mean()
        print("layer", i, round(time.time() - t0), "s", flush=True)
    for x, m in zip(X, n): add("head", rms(x, SD["model.norm.weight"].float()), m)
    Ha["head"] = Ht["head"]; torch.save(Ha, out)     # the head only ever runs on text rows


def sim(src, qx, keep):
    d = torch.load(src); X, T = d["X"][::4], d["T"][::4]; n = [len(t) for t in T]; q = {}; keep = re.compile(keep)
    for e in qx.split(";"): f, _, p = e.partition("@"); q.update({k: v for k, v in load_file(f).items() if not p or re.fullmatch(p, k.rsplit(".", 1)[0])})
    def get(name, w):
        if keep.fullmatch(name): return int8(w)
        l, ix = q[name + ".lut"].float(), q[name + ".idx"].long(); return torch.gather(l, 1, ix.reshape(len(l), -1)).reshape(ix.shape) * q[name + ".s"].float()[:, None]
    def logp(W, H):
        Y = list(X)
        for i in range(NL): w = W(i); Y = [layer(i, w, x) for x in Y]
        return [F.log_softmax(rms(x[-m - 1:-1], SD["model.norm.weight"].float()) @ H.T, -1) for x, m in zip(Y, n)]
    a = logp(FP, torch.cat(head_parts())); b = logp(lambda i: {k: get(f"L{i}.{k}", w) for k, w in FP(i).items()}, torch.cat([get(f"head.{j}", w) for j, w in enumerate(head_parts())])); N = sum(n)
    print(json.dumps({"kl": round(sum(float((p.exp() * (p - r)).sum()) for p, r in zip(a, b)) / N, 5), "top1": round(sum(int((p.argmax(-1) == r.argmax(-1)).sum()) for p, r in zip(a, b)) / N, 4)}))


if __name__ == "__main__": {"prompts": prompts, "hessians": hessians, "sim": sim}[sys.argv[1]](*sys.argv[2:])
