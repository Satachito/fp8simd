#!/usr/bin/env python3
"""compare_ref.py - check fp8llm against Hugging Face transformers on CPU.

The FP8 checkpoint is dequantized (W = w_fp8 * scale) into an FP32 transformers model.
  --mode w8a16 : plain FP32 activations (what transformers computes for a dequantized model)
  --mode w8a8  : activations quantized to E4M3 before every linear exactly like fp8llm /
                 vLLM do (dynamic per-token[-group] or static input_scale)
Reports greedy continuation tokens and per-position logit agreement with fp8llm (-L dump).

usage: python3 compare_ref.py <hf_dir> <model.fp8l> --prompt "..." [--chat] [--steps 32]
needs: torch, transformers, numpy, ml_dtypes
"""
import argparse, json, os, subprocess, sys
import numpy as np
import torch
import transformers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_hf import SafeTensors  # noqa: E402

E4M3_MAX = 448.0


def load_ref(src, mode):
    cfg = transformers.AutoConfig.from_pretrained(src)
    qc = getattr(cfg, "quantization_config", None)
    if qc is not None:
        del cfg.quantization_config
    model = transformers.AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float32).eval()
    st = SafeTensors(src)
    sd, act = {}, {}
    for k in st.index:
        if k.endswith((".weight_scale", ".weight_scale_inv", ".input_scale")):
            continue
        w = torch.from_numpy(st.f32(k).copy())
        p = k[:-len(".weight")] if k.endswith(".weight") else None
        if p and st.dtype(k) == "F8_E4M3":
            if p + ".weight_scale_inv" in st:
                s = torch.from_numpy(st.f32(p + ".weight_scale_inv").copy())
                nbn, nbk = s.shape
                N, K = w.shape
                bn, bk = -(-N // nbn), -(-K // nbk)
                w = w * s.repeat_interleave(bn, 0)[:N].repeat_interleave(bk, 1)[:, :K]
                act[p] = ("group", bk)
            else:
                s = torch.from_numpy(st.f32(p + ".weight_scale").copy()).reshape(-1)
                w = w * (s.reshape(-1, 1) if s.numel() > 1 else s)
                if p + ".input_scale" in st:
                    act[p] = ("static", float(st.f32(p + ".input_scale").reshape(-1)[0]))
                else:
                    act[p] = ("group", w.shape[1])
        sd[k] = w
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [m for m in missing if not m.endswith("lm_head.weight")]
    if missing or unexpected:
        print("warning: missing", missing[:5], "unexpected", unexpected[:5])
    if getattr(cfg, "tie_word_embeddings", False):
        model.tie_weights()
    if mode == "w8a8":
        import ml_dtypes

        def q(x, kind, arg):
            sh = x.shape
            if kind == "static":
                s = torch.tensor(arg, dtype=x.dtype)
                y = (x / s).clamp(-E4M3_MAX, E4M3_MAX)
                y = y.to(torch.float8_e4m3fn).to(x.dtype) * s
                return y.reshape(sh)
            g = x.reshape(-1, sh[-1] // arg, arg)
            s = g.abs().amax(-1, keepdim=True) / E4M3_MAX
            s = torch.where(s > 0, s, torch.ones_like(s))
            y = (g / s).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(x.dtype) * s
            return y.reshape(sh)

        for name, mod in model.named_modules():
            if name in act:
                kind, arg = act[name]
                mod.register_forward_pre_hook(lambda m, inp, kind=kind, arg=arg: (q(inp[0], kind, arg),))
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("fp8l")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--mode", choices=["w8a16", "w8a8"], default="w8a8")
    ap.add_argument("--noise-floor", action="store_true",
                    help="also compare the FP32 reference with an FP64 run of itself: W8A8 is chaotic "
                         "(one E4M3 rounding flip moves an activation by up to 6%%), so this is the best "
                         "agreement any implementation can expect")
    ap.add_argument("--engine", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp8llm"))
    a = ap.parse_args()
    torch.set_grad_enabled(False)

    tok = transformers.AutoTokenizer.from_pretrained(a.hf_dir)
    if a.chat:
        kw = {"enable_thinking": False} if "qwen" in a.hf_dir.lower() else {}
        text = tok.apply_chat_template([{"role": "user", "content": a.prompt}], tokenize=False,
                                       add_generation_prompt=True, **kw)
        ids = tok(text, add_special_tokens=False)["input_ids"]
    else:
        ids = tok(a.prompt)["input_ids"]

    # 1) tokenizer: fp8llm's C tokenizer must give the same ids
    cmd = [a.engine, a.fp8l, "-n", "1", "-q", "-i", a.prompt] + (["-c"] if a.chat else [])
    out = subprocess.run(cmd + ["-L", "/tmp/_tokcheck.bin"], capture_output=True, text=True)
    n_engine = os.path.getsize("/tmp/_tokcheck.bin") // 4
    print("prompt tokens (HF):", len(ids))

    # 2) reference greedy generation
    model = load_ref(a.hf_dir, a.mode)
    eos = model.generation_config.eos_token_id
    gen = model.generate(torch.tensor([ids]), max_new_tokens=a.steps, do_sample=False,
                         eos_token_id=eos, pad_token_id=tok.pad_token_id or 0)[0].tolist()
    ref_new = gen[len(ids):]
    all_ids = ids + ref_new
    ref_logits = model(torch.tensor([all_ids])).logits[0].numpy()

    # 3) fp8llm teacher-forced on the same ids (logits per position) + its own greedy run
    subprocess.run([a.engine, a.fp8l, "-I", ",".join(map(str, all_ids)), "-n", "1", "-q", "-L", "/tmp/_lg.bin"],
                   capture_output=True, check=True)
    V = ref_logits.shape[1]
    eng_logits = np.fromfile("/tmp/_lg.bin", dtype=np.float32).reshape(-1, V)[:len(all_ids)]
    r = subprocess.run([a.engine, a.fp8l, "-I", ",".join(map(str, ids)), "-n", str(a.steps), "-q"],
                       capture_output=True, text=True, check=True)
    eng_new = [int(x) for x in r.stdout.split()]

    # tokenizer check via logit dump length (one row per prompt position)
    eng_prompt_len = n_engine // V
    print(f"C tokenizer: {eng_prompt_len} tokens -> {'MATCH' if eng_prompt_len == len(ids) else 'DIFF'}")
    def stats(x, y):
        cos = [float(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)) for u, v in zip(x, y)]
        px = torch.log_softmax(torch.from_numpy(x).double(), -1)
        py = torch.log_softmax(torch.from_numpy(y).double(), -1)
        kl = (px.exp() * (px - py)).sum(-1).mean().item()
        return min(cos), np.mean(cos), np.mean(x.argmax(1) == y.argmax(1)) * 100, kl

    c0, c1, t1, kl = stats(ref_logits, eng_logits)
    print(f"[{a.mode}] fp8llm vs reference ({len(all_ids)} positions): cosine min {c0:.5f} mean {c1:.5f}, "
          f"top-1 agreement {t1:.1f}%, KL {kl:.5f}")
    if a.noise_floor:
        ref64 = model.double()(torch.tensor([all_ids])).logits[0].float().numpy()
        c0, c1, t1, kl = stats(ref64, ref_logits)
        print(f"[{a.mode}] noise floor, reference FP32 vs FP64: cosine min {c0:.5f} mean {c1:.5f}, "
              f"top-1 agreement {t1:.1f}%, KL {kl:.5f}")
    same = 0
    for x, y in zip(ref_new, eng_new):
        if x != y:
            break
        same += 1
    print(f"greedy: reference {len(ref_new)} tokens, fp8llm {len(eng_new)} tokens, identical prefix {same}")
    print("  ref   :", repr(tok.decode(ref_new)))
    print("  fp8llm:", repr(tok.decode(eng_new)))


if __name__ == "__main__":
    main()
