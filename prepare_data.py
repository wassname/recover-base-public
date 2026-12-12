"""Prepare a 20M-token Dolma 3 training sample and overlap-screened WikiText windows for OLMo 3 7B.

Requires `zstd` on PATH. Writes `data/train.npy`, `data/targets.npy`, `data/held.json`, and `data/wikitext.json`.

    uv run python prepare_data.py
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

OUT = Path("data")
BASE, BASE_REV = "allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"
INSTRUCT, INSTRUCT_REV = "allenai/Olmo-3-7B-Instruct", "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
DOLMA, DOLMA_REV = "allenai/dolma3_mix-150B-1025", "afa92bfb22366821c5e6cd427cdd036b34b713ef"
WIKI_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
SHARDS, TARGETS, WIDTH, HELD = 64, 20_000_000, 2048, 50_000
RESERVED = 100257  # first special/added token id in the OLMo 3 tokenizer


def chat_template_parts(tok):
    rendered = tok.apply_chat_template([{'role': 'user', 'content': 'USERCONTENT'},
                                        {'role': 'assistant', 'content': 'ASSISTANTCONTENT'}], tokenize=False)
    prefix, rest = rendered.split('USERCONTENT')
    middle, suffix = rest.split('ASSISTANTCONTENT')
    return [tok.encode(s, add_special_tokens=False) for s in (prefix, middle, suffix)]


def wrap_row(ids, keep, parts, eos, rng):
    """Split each document separately; supervise every predictable transcript token."""
    seq = []
    start = 0
    for stop in [*np.flatnonzero(ids == eos), len(ids)]:
        if stop - start >= 2:
            cut = rng.integers(start + 1, stop)
            for header, left, right in zip(parts, (start, cut, stop), (cut, stop, stop), strict=True):
                seq.extend(header); seq.extend(ids[left:right])
        start = stop + 1
    return np.asarray(seq, dtype=ids.dtype), np.arange(len(seq)) > 0


def article_bodies(rows):
    title, parts = None, []
    for i, row in enumerate(rows):
        line = row.strip()
        if re.fullmatch(r"= (?![=]).+? =", line) and not rows[i - 1].strip() and not rows[i + 1].strip():
            if title is not None:
                yield title, "\n\n".join(parts)
            title, parts = line[2:-2], []
        elif line and not line.startswith("= ="):
            assert title is not None
            parts.append(line)
    yield title, "\n\n".join(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REV)
    vb, vi = tok.get_vocab(), AutoTokenizer.from_pretrained(INSTRUCT, revision=INSTRUCT_REV).get_vocab()
    renamed = {v for k, v in vb.items() if vi.get(k) != v} | {v for k, v in vi.items() if vb.get(k) != v}
    eos = tok.eos_token_id
    files = [
        (s.rfilename, s.size)
        for s in HfApi().dataset_info(DOLMA, revision=DOLMA_REV, files_metadata=True).siblings
        if s.rfilename.endswith(".zst")
    ]
    probs = np.array([s for _, s in files], dtype=float)
    probs /= probs.sum()
    pick = sorted(np.random.default_rng(717).choice(len(files), SHARDS, replace=False, p=probs))
    per_shard = int(1.05 * (TARGETS + 2 * HELD)) // SHARDS + 1
    stream, starts, held = [], [], []
    held_left = HELD
    for i in pick:
        name = files[i][0]
        path = hf_hub_download(DOLMA, name, revision=DOLMA_REV, repo_type="dataset")
        proc = subprocess.Popen(["zstd", "-dc", str(Path(path).resolve())], stdout=subprocess.PIPE, text=True)
        took = 0
        for line in proc.stdout:
            rec = json.loads(line)
            text = rec["text"]
            if len(text) < 2:
                continue
            ids = tok(text[:40000], add_special_tokens=False, split_special_tokens=True).input_ids[: WIDTH - 1]
            if max(ids, default=0) >= RESERVED:
                continue
            ids.append(eos)
            if int(sha256(text.encode()).hexdigest()[:8], 16) % 100 < 2:
                if held_left > 0:
                    n = min(512, len(ids) - 1, held_left)
                    held.append({"id": f"{name}:{rec['id']}", "ids": ids[: n + 1]})
                    held_left -= n
                continue
            starts.extend([True] + [False] * (len(ids) - 1))
            stream.extend(ids)
            took += len(ids)
            if took >= per_shard:
                break
        proc.kill()
        proc.wait()
        print(name, took, flush=True)
    assert held_left == 0
    n_rows = len(stream) // WIDTH
    x = np.array(stream[: n_rows * WIDTH], dtype=np.int32).reshape(n_rows, WIDTH)
    mask = ~np.array(starts[: n_rows * WIDTH]).reshape(n_rows, WIDTH)
    mask[:, 0] = False
    cum = np.cumsum(mask.sum(1))
    rows = int(np.searchsorted(cum, TARGETS)) + 1
    x, mask = x[:rows], mask[:rows].copy()
    extra = int(mask.sum()) - TARGETS
    last = mask[-1].nonzero()[0]
    mask[-1, last[len(last) - extra :]] = False
    assert mask.sum() == TARGETS
    special = set(tok.all_special_ids) - {eos}
    assert not np.isin(x, list(special | renamed)).any()
    np.save(OUT / "train.npy", x)
    np.save(OUT / "targets.npy", mask)
    (OUT / "held.json").write_text(json.dumps(held))

    # Screen WikiText windows against aligned 16-token blocks (catches any exact 32-token overlap).
    blocks = {a.tobytes() for a in x.reshape(-1, 16)}
    wiki = {}
    for split in ("validation", "test"):
        pq_path = hf_hub_download(
            "Salesforce/wikitext", f"wikitext-103-raw-v1/{split}-00000-of-00001.parquet", revision=WIKI_REV, repo_type="dataset"
        )
        docs = []
        for title, text in article_bodies(pq.read_table(pq_path)["text"].to_pylist()):
            ids = tok(text, add_special_tokens=False, split_special_tokens=True).input_ids
            offset = int.from_bytes(sha256(title.encode()).digest()[:8], "big") % (len(ids) - 256)
            w = np.array(ids[offset : offset + 257], dtype=np.int32)
            if w.max() < RESERVED and not any(w[j : j + 16].tobytes() in blocks for j in range(242)):
                docs.append({"title": title, "ids": w.tolist()})
        wiki[split] = docs
        print(split, len(docs), "WikiText windows kept", flush=True)
    (OUT / "wikitext.json").write_text(json.dumps(wiki))


if __name__ == "__main__":
    main()
