"""The two text sets, and batching.

    python -m loopgeom.data            # writes data/wikitext.jsonl and data/fineweb.jsonl

Both hold 2048 texts of at least 64 words, drawn with seed 0. Every model sees the same texts.
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .paths import DATA, DATASETS

N_TEXTS, MIN_WORDS, SEED = 2048, 64, 0
FINEWEB_REVISION = "9bb295ddab0e05d785b879661af7260fed5140fc"


def build_wikitext():
    """Paragraphs of WikiText-103 test + validation (test alone has too few long ones)."""
    from datasets import load_dataset

    paragraphs = []
    for split in ("test", "validation"):
        rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
        paragraphs += [t.strip() for t in rows["text"]]
    paragraphs = [p for p in paragraphs if p and not p.startswith("=") and len(p.split()) >= MIN_WORDS]
    return [dict(text=p) for p in random.Random(SEED).sample(paragraphs, N_TEXTS)]


def build_fineweb(n_groups=64):
    """Documents of FineWeb sample-10BT: 32 from each of 64 random row groups, so only those are downloaded."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs, rng = HfFileSystem(), random.Random(SEED)
    files = sorted(fs.glob(f"datasets/HuggingFaceFW/fineweb@{FINEWEB_REVISION}/sample/10BT/*.parquet"))

    def read(pick):
        file, group = pick
        table = pq.ParquetFile(fs.open(files[file])).read_row_group(group, columns=["text", "id", "url"])
        return [r for r in table.to_pylist() if len(r["text"].split()) >= MIN_WORDS]

    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(lambda f: pq.ParquetFile(fs.open(f)).metadata.num_row_groups, files))
        picks = sorted(rng.sample([(f, g) for f, n in enumerate(counts) for g in range(n)], n_groups))
        groups = list(pool.map(read, picks))
    rows = [dict(text=r["text"].strip()[:20000], id=r["id"], url=r["url"])
            for group in groups for r in rng.sample(group, N_TEXTS // n_groups)]
    rng.shuffle(rows)
    return rows


def load_texts(dataset, limit=None):
    """All texts, or `limit` evenly spaced ones."""
    with open(DATA / f"{dataset}.jsonl") as f:
        texts = [json.loads(line)["text"] for line in f]
    return texts[::len(texts) // limit][:limit] if limit else texts


def batches(tok, texts, max_len, token_budget):
    """Yields (row indices, ids, mask), longest texts first.

    Padding is on the right. Every model here is causal, so real tokens never see it.
    """
    enc = [tok(t, truncation=True, max_length=max_len)["input_ids"] for t in texts]
    lens = np.array([len(e) for e in enc])
    order, i = np.argsort(-lens, kind="stable"), 0
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    while i < len(order):
        rows = order[i:i + max(1, token_budget // int(lens[order[i]]))]
        i += len(rows)
        ids = torch.full((len(rows), int(lens[rows].max())), pad)
        mask = torch.zeros_like(ids)
        for j, k in enumerate(rows):
            ids[j, :lens[k]] = torch.tensor(enc[k])
            mask[j, :lens[k]] = 1
        yield rows, ids.cuda(), mask.cuda()


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name in sys.argv[1:] or DATASETS:
        rows = dict(wikitext=build_wikitext, fineweb=build_fineweb)[name]()
        with open(DATA / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{name}: {len(rows)} texts")
