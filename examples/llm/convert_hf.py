#!/usr/bin/env python3
"""convert_hf.py - Hugging Face FP8 checkpoint -> fp8llm model + tokenizer files.

Supported architectures: LlamaForCausalLM, Qwen3ForCausalLM.
Supported weight formats (detected per tensor):
  * Qwen "fp8" block-wise:      weight (F8_E4M3) + weight_scale_inv [ceil(N/bn), ceil(K/bk)]
  * compressed-tensors (RedHat): weight (F8_E4M3) + weight_scale  [N,1] (channel) or [] / [1] (tensor)
                                 optional input_scale (static per-tensor activation scale)
  * plain BF16/F16/F32 linear:   quantized here to E4M3 with per-output-channel scales

Needs only numpy + ml_dtypes (no torch):  pip install numpy ml_dtypes
usage: python3 convert_hf.py <hf_model_dir> <out.fp8l> [--tokenizer out.tok] [--head bf16|fp8]
"""
import argparse, json, os, struct, sys, glob, unicodedata
import numpy as np
import ml_dtypes

MAGIC, VERSION = b"FP8L", 1
ST_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": ml_dtypes.bfloat16,
             "F8_E4M3": np.uint8, "I64": np.int64, "I32": np.int32, "U8": np.uint8}
E4M3_MAX = 448.0


class SafeTensors:
    """minimal lazy safetensors reader (fp8 kept as raw uint8 bytes)."""
    def __init__(self, model_dir):
        self.index = {}
        for fn in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
            with open(fn, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hl))
            mm = np.memmap(fn, dtype=np.uint8, mode="r")
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (mm, 8 + hl, v)
        if not self.index:
            sys.exit(f"no *.safetensors in {model_dir}")

    def __contains__(self, k):
        return k in self.index

    def dtype(self, k):
        return self.index[k][2]["dtype"]

    def get(self, k):
        mm, base, v = self.index[k]
        b, e = v["data_offsets"]
        dt = ST_DTYPES[v["dtype"]]
        return np.frombuffer(mm[base + b: base + e], dtype=dt).reshape(v["shape"])

    def f32(self, k):
        a = self.get(k)
        if self.dtype(k) == "F8_E4M3":
            a = a.view(ml_dtypes.float8_e4m3fn)
        return a.astype(np.float32)


def q_e4m3(x):
    """float32 -> E4M3 bytes, round-to-nearest-even, saturating."""
    return np.clip(x, -E4M3_MAX, E4M3_MAX).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)


def quant_rows(w):
    """per-row (output channel) E4M3 quantization of a float matrix."""
    amax = np.abs(w).max(axis=1, keepdims=True)
    s = np.where(amax > 0, amax / E4M3_MAX, 1.0).astype(np.float32)
    return q_e4m3(w / s), s.reshape(-1)


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")

    def pad(self, a=64):
        p = (-self.f.tell()) % a
        if p:
            self.f.write(b"\0" * p)

    def thdr(self, kind, N, K, bn=0, bk=0, in_scale=0.0, layout=0):
        self.pad()
        self.f.write(struct.pack("<5ifi", kind, N, K, bn, bk, in_scale, layout).ljust(64, b"\0"))

    def vec(self, v):
        v = np.ascontiguousarray(v, dtype=np.float32).reshape(-1)
        self.thdr(0, v.size, 1)
        self.f.write(v.tobytes())

    def fp8(self, q, scales, bn, bk, in_scale=0.0, kmajor=False):
        """kmajor: store K-block by K-block ([nbk][N][bk]) so that the engine's per-block
        GEMV calls stream contiguous memory instead of 128-byte pieces of every row."""
        N, K = q.shape
        nbn, nbk = -(-N // bn), -(-K // bk)
        scales = np.ascontiguousarray(scales, dtype=np.float32).reshape(-1)
        assert scales.size == nbn * nbk, (q.shape, bn, bk, scales.shape)
        kmajor = kmajor and nbk > 1
        self.thdr(1, N, K, bn, bk, in_scale, int(kmajor))
        self.f.write(scales.tobytes())
        self.pad()
        q = np.asarray(q, dtype=np.uint8)
        if kmajor:
            for kb in range(nbk):
                self.f.write(np.ascontiguousarray(q[:, kb * bk:(kb + 1) * bk]).tobytes())
        else:
            self.f.write(np.ascontiguousarray(q).tobytes())

    def bf16(self, w):
        N, K = w.shape
        self.thdr(2, N, K)
        self.f.write(np.ascontiguousarray(w.astype(ml_dtypes.bfloat16)).view(np.uint16).tobytes())


def linear(st, w, prefix, kmajor=True):
    """write one linear layer, auto-detecting its quantization format."""
    wk = prefix + ".weight"
    if st.dtype(wk) == "F8_E4M3":
        q = st.get(wk)
        N, K = q.shape
        in_scale = float(st.f32(prefix + ".input_scale").reshape(-1)[0]) if prefix + ".input_scale" in st else 0.0
        if prefix + ".weight_scale_inv" in st:                 # Qwen / DeepSeek block-wise
            s = st.f32(prefix + ".weight_scale_inv")
            nbn, nbk = s.shape
            bn, bk = -(-N // nbn), -(-K // nbk)
            # HF uses fixed 128x128 blocks; recover the block size from the grid
            for cand in (128, 64, 256):
                if -(-N // cand) == nbn and -(-K // cand) == nbk:
                    bn = bk = cand
                    break
            w.fp8(q, s, bn, bk, in_scale, kmajor)
            return "block%dx%d" % (bn, bk)
        s = st.f32(prefix + ".weight_scale").reshape(-1)       # compressed-tensors
        if s.size == 1:
            w.fp8(q, s, N, K, in_scale)
            kind = "tensor"
        elif s.size == N:
            w.fp8(q, s, 1, K, in_scale)
            kind = "channel"
        else:
            sys.exit(f"{prefix}: unsupported weight_scale shape {s.shape}")
        return kind + ("+static_act" if in_scale else "")
    q, s = quant_rows(st.f32(wk))                              # unquantized source
    w.fp8(q, s, 1, q.shape[1])
    return "requant-channel"


def convert_model(src, dst, head):
    cfg = json.load(open(os.path.join(src, "config.json")))
    arch = cfg["architectures"][0]
    if arch not in ("LlamaForCausalLM", "Qwen3ForCausalLM"):
        sys.exit(f"unsupported architecture {arch}")
    st = SafeTensors(src)
    qwen = arch == "Qwen3ForCausalLM"
    dim, L = cfg["hidden_size"], cfg["num_hidden_layers"]
    nh = cfg["num_attention_heads"]
    nkv = cfg.get("num_key_value_heads", nh)
    hd = cfg.get("head_dim") or dim // nh
    vocab = cfg["vocab_size"]
    tied = bool(cfg.get("tie_word_embeddings", False)) or "lm_head.weight" not in st
    rs = cfg.get("rope_scaling") or {}
    rtype = rs.get("rope_type", rs.get("type"))
    if rtype not in (None, "default", "llama3"):
        sys.exit(f"unsupported rope_scaling {rs}")
    llama3 = rtype == "llama3"
    rope_theta = cfg.get("rope_theta", (cfg.get("rope_parameters") or {}).get("rope_theta", 10000.0))

    w = Writer(dst)
    hdr = struct.pack("<4si", MAGIC, VERSION)
    hdr += struct.pack("<11i", 1 if qwen else 0, dim, cfg["intermediate_size"], L, nh, nkv, hd, vocab,
                       cfg.get("max_position_embeddings", 4096), int(tied), int(qwen))
    hdr += struct.pack("<5fi", rope_theta, cfg.get("rms_norm_eps", 1e-6),
                       rs.get("factor", 0.0) if llama3 else 0.0, rs.get("low_freq_factor", 1.0),
                       rs.get("high_freq_factor", 4.0), rs.get("original_max_position_embeddings", 8192))
    w.f.write(hdr.ljust(256, b"\0"))

    def emb_like(key):
        if st.dtype(key) == "F8_E4M3":            # quantized head: reuse its own format
            return linear(st, w, key[:-len(".weight")], kmajor=False)
        m = st.f32(key)
        if head == "bf16":
            w.bf16(m)
            return "bf16"
        q, s = quant_rows(m)
        w.fp8(q, s, 1, m.shape[1])
        return "requant-channel"

    kinds = {}
    print("embed:", emb_like("model.embed_tokens.weight"))
    for l in range(L):
        p = f"model.layers.{l}."
        w.vec(st.f32(p + "input_layernorm.weight"))
        if qwen:
            w.vec(st.f32(p + "self_attn.q_norm.weight"))
            w.vec(st.f32(p + "self_attn.k_norm.weight"))
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
            kinds.setdefault(linear(st, w, p + n), set()).add(n)
        w.vec(st.f32(p + "post_attention_layernorm.weight"))
        for n in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            kinds.setdefault(linear(st, w, p + n), set()).add(n)
    w.vec(st.f32("model.norm.weight"))
    if not tied:
        print("lm_head:", emb_like("lm_head.weight"))
    for k, v in kinds.items():
        print(f"linear format {k}: {sorted(v)}")
    print(f"{arch}: dim={dim} layers={L} heads={nh}/{nkv} head_dim={hd} vocab={vocab} tied={tied} "
          f"rope={rtype or 'default'} -> {dst} ({w.f.tell() / 1e6:.1f} MB)")
    w.f.close()
    return cfg


# ---------------------------------------------------------------- tokenizer
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def uni_ranges(pred):
    out, start = [], None
    for cp in range(0x110000):
        ok = pred(cp)
        if ok and start is None:
            start = cp
        elif not ok and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, 0x10FFFF))
    return out


def convert_tokenizer(src, dst, vocab_size):
    tj = json.load(open(os.path.join(src, "tokenizer.json"), encoding="utf-8"))
    model = tj["model"]
    if model.get("type") != "BPE":
        sys.exit("only byte-level BPE tokenizers are supported")
    pre = json.dumps(tj.get("pre_tokenizer"))
    if "ByteLevel" not in pre:
        sys.exit("only byte-level BPE tokenizers are supported")
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    toks = {}
    for s, i in model["vocab"].items():
        toks[i] = (bytes(u2b[c] for c in s), 0)
    for a in tj.get("added_tokens", []):
        toks[a["id"]] = (a["content"].encode("utf-8"), 1)   # added tokens are matched verbatim in text
    n = max(vocab_size, max(toks) + 1)
    merges = []
    vocab = model["vocab"]
    for m in model.get("merges", []):
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    cfg = {}
    for fn in ("generation_config.json", "config.json"):
        p = os.path.join(src, fn)
        if os.path.exists(p):
            cfg = {**json.load(open(p)), **cfg}
    bos = cfg.get("bos_token_id")
    eos = cfg.get("eos_token_id")
    eos = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
    pp = json.dumps(tj.get("post_processor"))
    add_bos = int(bos is not None and "TemplateProcessing" in pp and toks.get(bos, (b"",))[0].decode() in pp)
    ndig = 3 if "\\p{N}{1,3}" in pre else 1
    L = uni_ranges(lambda c: unicodedata.category(chr(c)).startswith("L"))
    N = uni_ranges(lambda c: unicodedata.category(chr(c)).startswith("N"))
    with open(dst, "wb") as f:
        f.write(struct.pack("<4s8i", b"FP8T", 1, n, len(merges), int(bool(model.get("ignore_merges"))),
                            -1 if bos is None else bos, add_bos, ndig, len(eos)))
        f.write(struct.pack(f"<{len(eos)}i", *eos))
        for i in range(n):
            b, sp = toks.get(i, (b"", 0))
            f.write(struct.pack("<HB", len(b), sp) + b)
        for m in merges:
            f.write(struct.pack("<3i", *m))
        for rr in (L, N):
            f.write(struct.pack("<i", len(rr)))
            for a, b in rr:
                f.write(struct.pack("<2i", a, b))
    print(f"tokenizer: {n} tokens, {len(merges)} merges, bos={bos} add_bos={add_bos} digits={ndig} eos={eos} -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--tokenizer", help="output tokenizer file (default: <out>.tok)")
    ap.add_argument("--head", choices=["fp8", "bf16"], default="bf16",
                    help="unquantized embedding/lm_head: keep BF16 (default, matches the reference) or requantize "
                         "to E4M3 per row (about 25-30%% less memory traffic per token, slightly less accurate)")
    a = ap.parse_args()
    cfg = convert_model(a.src, a.out, a.head)
    if os.path.exists(os.path.join(a.src, "tokenizer.json")):
        convert_tokenizer(a.src, a.tokenizer or os.path.splitext(a.out)[0] + ".tok", cfg["vocab_size"])
