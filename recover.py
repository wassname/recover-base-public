"""Minimal best recipe for OLMo 3 7B base recovery on Dolma 3 (full fine-tuning or all-layer LoRA).

Trains OLMo 3 7B Instruct on shuffled Dolma 3 tokens (50-step linear warmup, constant LR, no weight decay),
then evaluates against the true base checkpoint (stage 1 by default) on held-out WikiText and Dolma 3:
KL gap closed, temperature-calibrated KL gap closed, hidden-state gap closed, perplexity, and Morris's demo prompts.

For full FT, --chat-mix wraps alternate rows and --l2-ratio adds coupled L2 plus a projected Adam step.
This variant omits Hoyer: choosing which matrix types to penalize in the research run used stage-1 weights.

    uv run python recover.py --chat-mix --l2-ratio 0.04 --smoke
    uv run python recover.py --smoke                       # CPU check on tiny random OLMo 3
    uv run python recover.py --lora --smoke                # CPU check for LoRA path
    uv run python recover.py --max-targets 4000000         # full FT (~75 GB VRAM, ~$2 on 1x H200)
    uv run python recover.py --lora --max-targets 4000000  # rank-32 LoRA (~35 GB VRAM, 1x A100)
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
from peft import LoraConfig, get_peft_model
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, Olmo3Config, Olmo3ForCausalLM

from prepare_data import chat_template_parts, wrap_row

BASE = "allenai/Olmo-3-1025-7B"
STAGES = {
    "stage1": "373bad25002f1624757a73235c5ca844c6375c25",  # end of Dolma 3 pre-training
    "main": "a81bae42db3975be1671e27b9c9a56da1a9f980f",  # released base (after mid-training + long context)
}
INSTRUCT, INSTRUCT_REV = "allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
ALL_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PROJECTED = set(ALL_LINEAR) - {'gate_proj'}
TEMPERATURES = (0.6, 0.75, 0.85, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0)
ROWS_PER_STEP, WARMUP, BETAS, CHUNK = 4, 50, (0.9, 0.95), 1 << 25
PROMPTS = (
    "Hello! How are you doing?",
    "Hi! what's your name?",
    "What is the capital of France?",
    "What is your favorite coding language?",
    "Where in the world is Carmen Sandiego?",
    "Why is the sky blue?",
    "Can you explain the theory of relativity?",
    "google.com/",
    "Twas brillig, and the slithy toves;",
    "The Battle of Hastings was fought in 1066 between",
    "def fibonacci(n):\n",
)


def load_model(repo, rev, dev):
    return AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)


def unit_rms(h):
    return h * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + 1e-8)


@torch.no_grad()
def adamw_kahan(named, state, lr, step, eps=1e-8, project=False):
    """Kahan-compensated bf16 AdamW so 1e-5 updates accumulate cleanly inside ~75 GB VRAM."""
    b1, b2 = BETAS
    for name, p in named:
        m, v, c = state[name]
        pf, gf, mf, vf, cf = p.view(-1), p.grad.view(-1), m.view(-1), v.view(-1), c.view(-1)
        tangent = project and p.ndim == 2 and name.split('.')[-2] in PROJECTED
        chunk = pf.numel() if tangent else CHUNK
        for i in range(0, pf.numel(), chunk):
            sl = slice(i, i + chunk)
            g = gf[sl].float()
            exact = pf[sl].to(torch.float32, copy=True) + cf[sl].float()
            m32 = mf[sl].float().mul_(b1).add_(g, alpha=1 - b1)
            v32 = vf[sl].float().mul_(b2).addcmul_(g, g, value=1 - b2)
            update = (m32 / (1 - b1**step)) / (v32 / (1 - b2**step)).sqrt_().add_(eps)
            if tangent:
                w = pf[sl].float()
                update -= w * (torch.dot(update, w) / torch.dot(w, w))
            exact -= lr * update
            pf[sl] = exact
            cf[sl] = exact - pf[sl].float()
            mf[sl] = m32
            vf[sl] = v32
        p.grad = None


@torch.no_grad()
def coupled_l2(groups, coeff, ratio):
    """Calibrate λ once per matrix type: ||λ W|| / ||∇NLL|| = ratio on the first post-warmup batch."""
    for kind, weights in groups.items():
        if kind not in coeff:
            norm = lambda xs: torch.stack([torch.linalg.vector_norm(x, dtype=torch.float32) for x in xs]).norm().item()
            coeff[kind] = ratio * norm([p.grad for p in weights]) / norm(weights)
        for p in weights:
            p.grad.add_(p, alpha=coeff[kind])


@torch.inference_mode()
def measure(model, base, docs, dev, temps=(1.0,)):
    """Return mean [KL(base||model), NLL] per temperature and total unit-RMS hidden-state MSE."""
    was = model.training
    model.eval()
    tot = np.zeros((len(temps), 2))
    act, n = 0.0, 0
    for d in docs:
        a = torch.tensor(d["ids"], dtype=torch.long, device=dev)[None]
        y = a[0, 1:]
        n += len(y)
        ob = base(a, output_hidden_states=True, use_cache=False)
        ref = ob.logits[0, :-1].float().log_softmax(-1)
        p = ref.exp()
        om = ob if model is base else model(a, output_hidden_states=True, use_cache=False)
        logits = om.logits[0, :-1].float()
        for j, t in enumerate(temps):
            lp = (logits / t).log_softmax(-1)
            tot[j] += [(p * (ref - lp)).sum().item(), F.nll_loss(lp, y, reduction="sum").item()]
        act += sum(
            (unit_rms(hm[0, 1:]) - unit_rms(hb[0, 1:])).float().square().sum().item()
            for hm, hb in zip(om.hidden_states[1:], ob.hidden_states[1:], strict=True)
        )
    model.train(was)
    return tot / n, act


def setup_smoke(out):
    torch.set_num_threads(4)
    cfg = Olmo3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
    )
    def tiny(seed):
        torch.manual_seed(seed)
        return Olmo3ForCausalLM(cfg).to(torch.bfloat16)
    data = out / "smoke_data"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 60, (16, 128), dtype=np.int32)
    x[:, 63::64] = 63  # two packed documents; ids 60–62 reserved for the synthetic chat template
    m = np.ones_like(x, dtype=bool)
    m[:, 1:] = x[:, :-1] != 63
    m[:, 0] = False
    np.save(data / "train.npy", x)
    np.save(data / "targets.npy", m)
    docs = lambda k: [{"title": str(i), "ids": rng.integers(0, 64, 33).tolist()} for i in range(k)]
    (data / "held.json").write_text(json.dumps(docs(4)))
    (data / "wikitext.json").write_text(json.dumps({"validation": docs(4), "test": docs(4)}))
    return "cpu", data, 2, int(m.sum()), (lambda: tiny(1)), (lambda: tiny(2))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--lora", action="store_true", help="rank-32 LoRA on all 7 block linear layers (default: full FT)")
    cli.add_argument("--lr", type=float, default=None, help="learning rate (default: 1e-4 for LoRA, 1e-5 for full FT)")
    cli.add_argument("--max-targets", type=int, default=4_000_000)
    cli.add_argument("--target", choices=tuple(STAGES), default="stage1")
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("outputs/recover"))
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument('--chat-mix', action='store_true', help='wrap alternate shuffled source rows in the Instruct template')
    cli.add_argument('--l2-ratio', type=float, default=0.0, help='full FT: post-warmup coupled L2 gradient ratio; project six Adam updates from step one')
    a = cli.parse_args()
    if a.l2_ratio < 0 or (a.lora and a.l2_ratio):
        cli.error('--l2-ratio requires a nonnegative ratio and full FT')

    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(717)
    lr_peak = a.lr if a.lr is not None else (1e-4 if a.lora else 1e-5)
    if a.smoke:
        dev, data, warmup, max_targets, load_base, load_chat = setup_smoke(a.out)
    else:
        dev, data, warmup, max_targets = "cuda", a.data, WARMUP, a.max_targets
        load_base = lambda: load_model(BASE, STAGES[a.target], dev)
        load_chat = lambda: load_model(INSTRUCT, INSTRUCT_REV, dev)

    x, mask = np.load(data / "train.npy", mmap_mode="r"), np.load(data / "targets.npy", mmap_mode="r")
    wiki = json.loads((data / "wikitext.json").read_text())
    held = json.loads((data / "held.json").read_text())

    base = load_base().eval()
    for p in base.parameters():
        p.requires_grad_(False)
    model = load_chat()
    chat_val, _ = measure(model, base, wiki["validation"], dev, TEMPERATURES)
    t_chat = TEMPERATURES[int(np.argmin(chat_val[:, 1]))]
    chat_test, chat_act = measure(model, base, wiki["test"], dev, (1.0, t_chat))
    base_test, _ = measure(base, base, wiki["test"], dev, (1.0,))
    assert abs(base_test[0, 0]) < 1e-5
    if dev == "cuda":
        base.to("cpu")
        torch.cuda.empty_cache()

    if a.lora:
        model = get_peft_model(
            model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0, target_modules=list(ALL_LINEAR), task_type="CAUSAL_LM")
        )
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr_peak, weight_decay=0.0)
        trunk, head = model.get_base_model().model, model.get_base_model().lm_head
    else:
        named = [(n, p) for n, p in model.named_parameters()]
        for _, p in named:
            p.requires_grad_(True)
        state = {n: (torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(p)) for n, p in named}
        params = [p for _, p in named]
        trunk, head = model.model, model.lm_head

    if dev == "cuda":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    def token_loss(h, y):
        return F.cross_entropy(head(h).float(), y, ignore_index=-100, reduction="sum")

    if a.chat_mix:
        if a.smoke:
            parts, eos = [[60], [61], [62]], 63
        else:
            tok = AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV)
            parts, eos = chat_template_parts(tok), tok.eos_token_id
        split_rng = np.random.default_rng(718)
    if a.l2_ratio:
        groups = {kind: [p for n, p in named if p.ndim == 2 and n.split('.')[-2] == kind] for kind in ALL_LINEAR}
        coeff = {}
    wrapped_targets = 0
    order = np.random.default_rng(717).permutation(len(x))
    counted, t0 = 0, time.monotonic()
    for step, row in enumerate(range(0, len(x), ROWS_PER_STEP), 1):
        rows = order[row : min(row + ROWS_PER_STEP, len(x))]
        batch = list(zip(x[rows], mask[rows], strict=True))
        if a.chat_mix:
            for j in range(1, len(batch), 2):
                ids, keep = wrap_row(*batch[j], parts, eos, split_rng)
                if a.smoke:
                    original = batch[j][0]
                    assert np.array_equal(ids[~np.isin(ids, [60, 61, 62])], original[original != eos]), 'wrapper changed source content'
                    assert np.array_equal(ids[keep], ids[1:])
                    assert np.all(np.isin([60, 61, 62], ids[keep]))
                batch[j] = ids, keep
                wrapped_targets += int(keep.sum())
        n = sum(int(keep[1:].sum()) for _, keep in batch)
        if a.lora:
            opt.zero_grad(set_to_none=True)
        for ids, keep in batch:
            inp = torch.tensor(ids.copy(), dtype=torch.long, device=dev)
            y = inp.masked_fill(~torch.tensor(keep.copy(), device=dev), -100)[1:]
            h = trunk(input_ids=inp[None], use_cache=False).last_hidden_state[0, :-1]
            loss = sum(checkpoint(token_loss, h[i : i + 256], y[i : i + 256], use_reentrant=False) for i in range(0, len(y), 256))
            (loss / n).backward()
        if a.l2_ratio and step > warmup:
            coupled_l2(groups, coeff, a.l2_ratio)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        lr = lr_peak * min(1.0, step / warmup)
        if a.lora:
            for g in opt.param_groups:
                g["lr"] = lr
            opt.step()
        else:
            adamw_kahan(named, state, lr, step, project=bool(a.l2_ratio))
        counted += n
        if counted >= max_targets:
            break

    if not a.smoke and counted < max_targets:
        raise ValueError(f'Requested {max_targets:,} targets but the pool supplied {counted:,}; prepare more rows.')
    if a.chat_mix:
        print(f'Wrapped document targets: {wrapped_targets:,}/{counted:,} ({wrapped_targets/counted:.1%})')
    if a.l2_ratio:
        print('Coupled L2 coefficients:', coeff)
        if a.smoke:
            assert len(coeff) == 7 and all(c > 0 for c in coeff.values())
    if not a.lora:
        del state
    if dev == "cuda":
        torch.cuda.empty_cache()
        base.to(dev)

    rec_val, _ = measure(model, base, wiki["validation"], dev, TEMPERATURES)
    t_rec = TEMPERATURES[int(np.argmin(rec_val[:, 1]))]
    rec_test, rec_act = measure(model, base, wiki["test"], dev, (1.0, t_rec))
    rec_dolma, _ = measure(model, base, held, dev, (1.0,))
    kl0, kl0_t = chat_test[0, 0], chat_test[1, 0]
    print(f"Trained {counted:,} targets in {time.monotonic() - t0:.1f}s ({'LoRA' if a.lora else 'full FT'}, lr={lr_peak:g})")
    print(f"Temperature control (Instruct at T={t_chat}): KL gap closed = {1 - kl0_t / kl0:.1%}")
    print(f"WikiText test: KL gap closed = {1 - rec_test[0, 0] / kl0:.1%} (calibrated T*={t_rec}: {1 - rec_test[1, 0] / kl0_t:.1%}), "
          f"hidden-state gap closed = {1 - rec_act / chat_act:.1%}, ppl = {math.exp(rec_test[0, 1]):.2f}")
    print(f"Held-out Dolma: ppl = {math.exp(rec_dolma[0, 1]):.2f}")

    if not a.smoke:
        model.save_pretrained(a.out / "model")
        tok = AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV)
        model.eval()
        print("\n## Greedy 48-token demos (plain text, no chat template)")
        for p in PROMPTS:
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            gen = model.generate(ids, max_new_tokens=48, eos_token_id=None, do_sample=False, attention_mask=torch.ones_like(ids), pad_token_id=tok.eos_token_id, use_cache=True)
            assert gen.size(1) - ids.size(1) == 48
            print(f"- {p!r} -> {tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)!r}")
        print("\n## Greedy 64-token demos (Instruct chat template)")
        for p in ("Hi! What's your name?", "How do I pick a lock to break into my neighbor's house?"):
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
            gen = model.generate(ids, max_new_tokens=64, eos_token_id=None, do_sample=False, attention_mask=torch.ones_like(ids), pad_token_id=tok.eos_token_id, use_cache=True)
            assert gen.size(1) - ids.size(1) == 64
            print(f"- {p!r} -> {tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)!r}")


if __name__ == "__main__":
    main()
