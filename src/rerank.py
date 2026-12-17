"""Learning-to-rank: fine-tune the bi-encoder on (reviews, product) pairs.

Each training query (5 reviews concatenated) has one positive product and
`n_neg` hard negatives sampled from its stage-1 top-100 candidates (gold
removed). Loss is InfoNCE over [positive, hard negatives, in-batch positives
of other queries]. After every epoch the catalog is re-encoded and the
held-out split is scored by full retrieval; the best epoch is used for test.
"""
import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from bm25 import doc_from_item, query_from_instance, write_submission
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def read_candidates(path: Path) -> dict[str, list[str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = [c for c in reader.fieldnames if c.startswith("item_id_")]
        return {row["query_id"]: [row[c] for c in cols] for row in reader}


class PairDataset(Dataset):
    def __init__(self, train, catalog_by_id, candidates, n_neg, neg_start, seed=42,
                 neg_depth=100, shuffle_prob=0.0, drop_prob=0.0, single_prob=0.0, teacher=None):
        self.teacher = teacher
        self.train = train
        self.catalog_by_id = catalog_by_id
        self.candidates = candidates
        self.n_neg = n_neg
        self.neg_start = neg_start
        self.neg_depth = neg_depth
        self.shuffle_prob = shuffle_prob
        self.drop_prob = drop_prob
        self.single_prob = single_prob
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.train)

    def make_query(self, inst):
        texts = [r["text"] for r in inst["reviews"]]
        u = self.rng.random()
        if u < self.single_prob:
            return self.rng.choice(texts)
        if self.rng.random() < self.drop_prob:
            texts = self.rng.sample(texts, self.rng.randint(2, len(texts) - 1))
        elif self.rng.random() < self.shuffle_prob:
            texts = self.rng.sample(texts, len(texts))
        return " ".join(texts)

    def __getitem__(self, idx):
        inst = self.train[idx]
        gold = inst["item_id"]
        teacher = None
        if self.teacher is not None:
            # teacher list = [gold, top-K non-gold candidates]; scores from the cross-encoder
            t_ids, t_scores = self.teacher[inst["query_id"]]
            pick = self.rng.sample(range(1 + self.neg_start, len(t_ids)), self.n_neg)
            negs = [t_ids[j] for j in pick]
            teacher = [float(t_scores[0])] + [float(t_scores[j]) for j in pick]
        else:
            cands = self.candidates[inst["query_id"]][self.neg_start:self.neg_depth]
            pool = [c for c in cands if c != gold]
            negs = self.rng.sample(pool, self.n_neg)
        return {
            "query": self.make_query(inst),
            "pos": doc_from_item(self.catalog_by_id[gold]),
            "negs": [doc_from_item(self.catalog_by_id[n]) for n in negs],
            "teacher": teacher,
        }


class BiEncoder(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)

    def forward(self, input_ids, attention_mask, **_):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)


def make_collate(tokenizer, max_len):
    def collate(batch):
        tok = lambda xs: tokenizer(xs, padding=True, truncation=True,
                                   max_length=max_len, return_tensors="pt")
        docs = [b["pos"] for b in batch] + [d for b in batch for d in b["negs"]]
        teacher = (torch.tensor([b["teacher"] for b in batch])
                   if batch[0]["teacher"] is not None else torch.zeros(0))
        return tok([b["query"] for b in batch]), tok(docs), teacher
    return collate


def distill_loss(q, d, n_neg, tau, teacher, temp):
    """KL(teacher || student) over each query's [gold, hard negatives]."""
    B = q.size(0)
    pos, neg = d[:B], d[B:].view(B, n_neg, -1)
    student = torch.cat([(q * pos).sum(-1, keepdim=True),
                         torch.einsum("bd,bnd->bn", q, neg)], dim=1) / tau
    target = F.softmax(teacher / temp, dim=1)
    return F.kl_div(F.log_softmax(student, dim=1), target, reduction="batchmean")


def load_teacher(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {q: (list(ids), s) for q, ids, s in zip(z["qids"], z["ids"], z["scores"])}


def contrastive_loss(q, d, n_neg, tau):
    """q: (B, D). d: (B + B*n_neg, D) = [positives; negatives grouped per query]."""
    B = q.size(0)
    pos, neg = d[:B], d[B:].view(B, n_neg, -1)
    in_batch = q @ pos.T                                   # (B, B), diagonal = gold
    hard = torch.einsum("bd,bnd->bn", q, neg)              # (B, n_neg)
    logits = torch.cat([in_batch, hard], dim=1) / tau
    return F.cross_entropy(logits, torch.arange(B, device=q.device))


@torch.no_grad()
def encode_texts(model, tokenizer, texts, device, max_len, bs=256):
    model.eval()
    out = []
    for i in tqdm(range(0, len(texts), bs), desc="encode", leave=False):
        enc = tokenizer(texts[i:i + bs], padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            out.append(model(**enc).float())
    return torch.cat(out)


@torch.no_grad()
def search(q_emb, doc_emb, k, block=1024):
    return torch.cat([(q_emb[i:i + block] @ doc_emb.T).topk(k, dim=1).indices
                      for i in range(0, len(q_emb), block)]).cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand-train", type=Path, default=Path("outputs/cand_train_top100.csv"))
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--n-neg", type=int, default=7)
    p.add_argument("--neg-start", type=int, default=0, help="skip the top-N candidates when sampling negatives")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--submit", type=Path, default=Path("submissions/finetuned.csv"))
    p.add_argument("--ckpt", type=Path, default=Path("outputs/finetuned.pt"))
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--init-ckpt", type=Path, default=None, help="start from a fine-tuned state dict")
    p.add_argument("--neg-depth", type=int, default=100, help="sample negatives from candidates[neg_start:neg_depth]")
    p.add_argument("--shuffle-prob", type=float, default=0.0, help="query aug: shuffle review order")
    p.add_argument("--drop-prob", type=float, default=0.0, help="query aug: keep a random 2-4 review subset")
    p.add_argument("--single-prob", type=float, default=0.0, help="query aug: use one random review")
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (larger models)")
    p.add_argument("--full-train", action="store_true",
                   help="train on all 20k instances for a fixed number of epochs (no model selection)")
    p.add_argument("--teacher", type=Path, default=None,
                   help="cross-encoder scores (teacher.py); negatives come from its lists")
    p.add_argument("--kd-weight", type=float, default=1.0)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--pseudo", type=Path, default=None, help="pseudo-label json (pseudo.py)")
    p.add_argument("--cand-test", type=Path, default=Path("outputs/cand_test_top100.csv"),
                   help="negatives for pseudo-labelled test queries")
    args = p.parse_args()

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    catalog = load_catalog()
    train_all = load_train()
    test = load_test()
    ids = [c["item_id"] for c in catalog]
    catalog_by_id = {c["item_id"]: c for c in catalog}
    doc_texts = [doc_from_item(c) for c in catalog]

    train, val = train_all[:-args.val_size], train_all[-args.val_size:]
    if args.full_train:
        train = train_all
    cand = read_candidates(args.cand_train)
    if args.pseudo:
        # self-training: unlabeled val/test queries with a confident pseudo-label join training
        by_qid = {t["query_id"]: t for t in val + test}
        pseudo = json.loads(args.pseudo.read_text(encoding="utf-8"))
        train = train + [{**by_qid[r["query_id"]], "item_id": r["item_id"]} for r in pseudo]
        cand.update(read_candidates(args.cand_test))
        print(f"[pseudo] +{len(pseudo)} pseudo-labelled queries -> {len(train)} training queries")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = BiEncoder(args.base_model).to(device)
    if args.init_ckpt:
        model.load_state_dict(torch.load(args.init_ckpt, map_location=device))
    if args.grad_ckpt:
        model.backbone.gradient_checkpointing_enable()

    loader = DataLoader(
        PairDataset(train, catalog_by_id, cand, args.n_neg, args.neg_start,
                    neg_depth=args.neg_depth, shuffle_prob=args.shuffle_prob,
                    drop_prob=args.drop_prob, single_prob=args.single_prob,
                    teacher=load_teacher(args.teacher) if args.teacher else None),
        batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=make_collate(tokenizer, args.max_len),
        generator=torch.Generator().manual_seed(42),
    )
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total), total)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    val_q = [query_from_instance(t) for t in val]
    val_gold = [t["item_id"] for t in val]

    def evaluate():
        d = encode_texts(model, tokenizer, doc_texts, device, args.max_len)
        q = encode_texts(model, tokenizer, val_q, device, args.max_len)
        preds = [[ids[j] for j in row] for row in search(q, d, 10)]
        return recall_at_k(preds, val_gold, 10), d

    r10, _ = evaluate()
    print(f"[epoch 0] val Recall@10={r10:.4f}")
    best, best_state = r10, copy.deepcopy(model.state_dict())

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (q_enc, d_enc, teacher) in enumerate(tqdm(loader, desc=f"epoch {epoch}"), 1):
            q_enc, d_enc = q_enc.to(device), d_enc.to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                q_emb, d_emb = model(**q_enc).float(), model(**d_enc).float()
                loss = contrastive_loss(q_emb, d_emb, args.n_neg, args.tau)
                if teacher.numel():
                    loss = loss + args.kd_weight * distill_loss(
                        q_emb, d_emb, args.n_neg, args.tau, teacher.to(device), args.kd_temp)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item()
        if args.full_train:   # val is part of training data: keep the last epoch
            print(f"[epoch {epoch}] loss={running / len(loader):.4f}")
            best_state = copy.deepcopy(model.state_dict())
            continue
        r10, _ = evaluate()
        print(f"[epoch {epoch}] loss={running / len(loader):.4f}  val Recall@10={r10:.4f}"
              + ("  *" if r10 > best else ""))
        if r10 > best:
            best, best_state = r10, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.ckpt)
    print(f"[best] val Recall@10={best:.4f}  -> {args.ckpt}")

    d = encode_texts(model, tokenizer, doc_texts, device, args.max_len)
    q = encode_texts(model, tokenizer, [query_from_instance(t) for t in test], device, args.max_len)
    preds = [[ids[j] for j in row] for row in search(q, d, 10)]
    write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
