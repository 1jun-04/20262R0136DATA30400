"""Per-review cross-encoder.

The standard cross-encoder reads the five reviews concatenated with the
product text, so long inputs are cut (71% of 5-review queries exceed 256
tokens). Here every review is paired with the product separately and the five
logits are aggregated (mean / max / logsumexp) into one product score.
Training is listwise over [gold + n_neg hard negatives], as in cross_rerank.py.
"""
import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from bm25 import doc_from_item, write_submission
from cross_rerank import score_pairs
from fuse import rrf
from rerank import read_candidates
from utils.io import load_catalog, load_train, load_test
from utils.metrics import recall_at_k
from utils.seed import seed_all

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
N_REV = 5
AMP_DTYPE = torch.float16   # autocast dtype for scoring; main() switches to bfloat16 with --bf16


def aggregate(logits, agg):
    """logits: (..., N_REV) -> (...)"""
    if agg == "max":
        return logits.amax(-1)
    if agg == "lse":
        return torch.logsumexp(logits, -1)
    return logits.mean(-1)


class GroupDataset(Dataset):
    def __init__(self, train, catalog_by_id, cand, n_neg, neg_depth, neg_skip=0, seed=42):
        self.train, self.catalog_by_id, self.cand = train, catalog_by_id, cand
        self.n_neg, self.neg_depth, self.neg_skip = n_neg, neg_depth, neg_skip
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.train)

    def __getitem__(self, idx):
        inst = self.train[idx]
        gold = inst["item_id"]
        # neg_skip: ignore the first ranks, where near-duplicates of the gold product sit
        pool = [c for i, c in enumerate(self.cand[inst["query_id"]][:self.neg_depth])
                if i >= self.neg_skip and c != gold]
        docs = [gold] + self.rng.sample(pool, self.n_neg)
        revs = [r["text"] for r in inst["reviews"]][:N_REV]
        # order: doc-major, review-minor -> reshape (n_docs, N_REV)
        return [(r, doc_from_item(self.catalog_by_id[d])) for d in docs for r in revs]


class EpochGroupDataset(GroupDataset):
    """Negatives depend only on (epoch, index), so a resumed run draws the same ones."""

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, idx):
        self.rng = random.Random(42 * 10**9 + self.epoch * 10**6 + idx)
        return super().__getitem__(idx)


def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_resumable(args, model, tok, train, catalog_by_id, cand_train, device, evaluate):
    """Training loop that writes its full state every --save-every batches to <ckpt>.state
    and continues from there when started again (power cut, reboot)."""
    group = args.n_neg + 1
    ds = EpochGroupDataset(train, catalog_by_id, cand_train, args.n_neg, args.neg_depth, args.neg_skip)
    n_batches = len(ds) // args.batch_size
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = n_batches // args.accum * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(0.1 * total), total)
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    scaler = torch.amp.GradScaler(enabled=device == "cuda" and not args.bf16)
    state_path = args.ckpt.with_name(args.ckpt.name + ".state")
    best_path = args.ckpt.with_name(args.ckpt.name + ".best")
    st = {"epoch": 1, "batch": 0, "running": 0.0, "best": -1.0}
    if state_path.exists():
        # load on CPU: RNG states must stay CPU tensors; load_state_dict moves the rest
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optim"])
        sched.load_state_dict(saved["sched"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["rng_cpu"])            # dropout continues exactly where it stopped
        if device == "cuda":
            torch.cuda.set_rng_state_all(saved["rng_cuda"])
        st = saved["st"]
        print(f"[resume] epoch {st['epoch']} batch {st['batch']}/{n_batches}", flush=True)

    def save_state():
        save_atomic({"model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "st": dict(st), "rng_cpu": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else None}, state_path)

    while st["epoch"] <= args.epochs:
        epoch = st["epoch"]
        ds.set_epoch(epoch)
        perm = np.random.RandomState(42 + epoch).permutation(len(ds))[:n_batches * args.batch_size]
        batches = perm.reshape(n_batches, args.batch_size).tolist()[st["batch"]:]
        loader = DataLoader(ds, batch_sampler=batches, collate_fn=make_collate(tok, args.max_len))
        model.train()
        optim.zero_grad()
        for enc in tqdm(loader, desc=f"epoch {epoch}", initial=st["batch"], total=n_batches):
            enc = enc.to(device)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=device == "cuda"):
                logits = model(**enc).logits.float().view(-1, group, N_REV)
            loss = F.cross_entropy(aggregate(logits, args.agg),
                                   torch.zeros(len(logits), dtype=torch.long, device=device))
            scaler.scale(loss / args.accum).backward()
            st["batch"] += 1
            st["running"] += loss.item()
            if st["batch"] % args.accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad()
                sched.step()
                if st["batch"] % args.save_every == 0:
                    save_state()
        last = epoch == args.epochs
        msg = f"[epoch {epoch}] loss={st['running'] / n_batches:.4f}"
        if last or not args.eval_last_only:
            r10, _ = evaluate(args.eval_k or args.rerank_k)
            msg += f"  val R@10={r10:.4f}" + ("  *" if r10 > st["best"] else "")
            if r10 > st["best"]:
                st["best"] = r10
                save_atomic(model.state_dict(), best_path)
        print(msg, flush=True)
        st.update(epoch=epoch + 1, batch=0, running=0.0)
        save_state()

    model.load_state_dict(torch.load(best_path, map_location=device))
    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(model.state_dict(), args.ckpt)
    state_path.unlink(missing_ok=True)
    best_path.unlink(missing_ok=True)


def make_collate(tok, max_len):
    def collate(batch):
        pairs = [p for group in batch for p in group]
        return tok([q for q, _ in pairs], [d for _, d in pairs], padding=True,
                   truncation="longest_first", max_length=max_len, return_tensors="pt")
    return collate


def score_pairs_fast(model, tok, pairs, device, max_len, bs=128):
    """Same scores as cross_rerank.score_pairs, faster: pairs are batched in length
    order (less padding) and the next batch is tokenized while the GPU runs."""
    from concurrent.futures import ThreadPoolExecutor
    model.eval()
    cap = max_len * 16   # characters; far beyond what max_len tokens can hold
    pairs = [(q[:cap], d[:cap]) for q, d in pairs]
    order = np.argsort([len(q) + len(d) for q, d in pairs], kind="stable")
    batches = [order[i:i + bs] for i in range(0, len(order), bs)]

    def encode(idx):
        return tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True,
                   truncation="longest_first", max_length=max_len, return_tensors="pt")

    out = np.empty(len(pairs), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=2) as pool:
        nxt = pool.submit(encode, batches[0]) if batches else None
        for b, idx in enumerate(tqdm(batches, desc="ce-score", leave=False)):
            enc = nxt.result().to(device)
            if b + 1 < len(batches):
                nxt = pool.submit(encode, batches[b + 1])
            with torch.no_grad(), torch.autocast(device_type=device, dtype=AMP_DTYPE, enabled=device == "cuda"):
                out[idx] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
    return out


def score_lists(model, tok, insts, cand_lists, catalog_by_id, device, max_len, k, agg, bs, chunk=200,
                raw=None, parts=None):
    # chunked so that at most chunk * k * 5 pairs are held in RAM.
    # parts: folder where every finished chunk is stored, so an interrupted run resumes there
    out, raws = [], []
    if parts is not None:
        Path(parts).mkdir(parents=True, exist_ok=True)
    for i in tqdm(range(0, len(insts), chunk), desc="review-ce"):
        sub, subl = insts[i:i + chunk], cand_lists[i:i + chunk]
        part = Path(parts) / f"{i:06d}_{k}.npy" if parts is not None else None
        if part is not None and part.exists():
            s = np.load(part).astype(np.float32)
        else:
            pairs = [(r["text"], doc_from_item(catalog_by_id[d]))
                     for t, cl in zip(sub, subl) for d in cl[:k] for r in t["reviews"][:N_REV]]
            s = score_pairs_fast(model, tok, pairs, device, max_len, bs=bs).reshape(len(sub), k, N_REV)
            if part is not None:   # write then rename, so a power cut never leaves a broken file
                tmp = part.with_name(part.stem + ".tmp.npy")
                np.save(tmp, s.astype(np.float32))
                tmp.replace(part)
        raws.append(s.astype(np.float16))
        out.append(aggregate(torch.from_numpy(s), agg).numpy())
    if raw is not None:   # per-review logits (n, k, 5), for trying other aggregations later
        np.save(raw, np.concatenate(raws))
    return np.concatenate(out)


def ranked(cand_lists, scores):
    return [[cl[j] for j in np.argsort(-s)] for cl, s in zip(cand_lists, scores)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", default="outputs/cand_long", help="prefix of *_train.csv / *_test.csv")
    p.add_argument("--base-model", default=CE_MODEL)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--agg", choices=["mean", "max", "lse"], default="mean")
    p.add_argument("--n-neg", type=int, default=7)
    p.add_argument("--neg-depth", type=int, default=50)
    p.add_argument("--neg-skip", type=int, default=0, help="do not draw negatives from the first ranks")
    p.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--eval-k", type=int, default=None, help="rerank depth for the per-epoch check")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4, help="groups per step (each = (n_neg+1)*5 pairs)")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--rerank-k", type=int, default=50)
    p.add_argument("--score-bs", type=int, default=256)
    p.add_argument("--vram-frac", type=float, default=0.6, help="max fraction of GPU memory for this process")
    p.add_argument("--skip-train", action="store_true", help="load --ckpt instead of training")
    p.add_argument("--val-only", action="store_true")
    p.add_argument("--train-only", action="store_true", help="stop after training (scoring done elsewhere)")
    p.add_argument("--ckpt", type=Path, default=Path("outputs/cross_review.pt"))
    p.add_argument("--save-scores", default=None, help="prefix: *_val.npy / *_test.npy")
    p.add_argument("--submit", type=Path, default=Path("submissions/review_ce.csv"))
    p.add_argument("--resumable", action="store_true",
                   help="save the training state regularly and continue from it after an interrupt")
    p.add_argument("--save-every", type=int, default=1000, help="batches between state saves (--resumable)")
    p.add_argument("--eval-last-only", action="store_true", help="validate only after the last epoch")
    p.add_argument("--bf16", action="store_true", help="bfloat16 autocast (for DeBERTa)")
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less VRAM)")
    args = p.parse_args()
    global AMP_DTYPE
    AMP_DTYPE = torch.bfloat16 if args.bf16 else torch.float16

    seed_all(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and args.vram_frac < 1.0:   # cap the caching allocator (shared 12 GB GPU)
        torch.cuda.set_per_process_memory_fraction(args.vram_frac)
    catalog, train_all, test = load_catalog(), load_train(), load_test()
    catalog_by_id = {c["item_id"]: c for c in catalog}
    train, val = train_all[:-args.val_size], train_all[-args.val_size:]
    cand_train = read_candidates(Path(f"{args.cand}_train.csv"))
    cand_test = read_candidates(Path(f"{args.cand}_test.csv"))
    val_cand = [cand_train[t["query_id"]] for t in val]
    test_cand = [cand_test[t["query_id"]] for t in test]
    gold = [t["item_id"] for t in val]

    tok = AutoTokenizer.from_pretrained(args.base_model)
    # fp32 master weights: some checkpoints (e.g. DeBERTa-v3) are stored in fp16, and AdamW
    # steps on fp16 weights turn into NaN; autocast handles the low-precision compute
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=1, dtype=torch.float32).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    group = args.n_neg + 1

    def parts_dir(split):
        return f"{args.save_scores}_{split}_parts" if args.save_scores else None

    def evaluate(k=args.rerank_k, raw=None, parts=None):
        s = score_lists(model, tok, val, val_cand, catalog_by_id, device, args.max_len,
                        k, args.agg, args.score_bs, raw=raw, parts=parts)
        return recall_at_k(ranked(val_cand, s), gold, 10), s

    def raw_path(split):
        return f"{args.save_scores}_{split}_raw.npy" if args.save_scores else None

    print(f"[stage-2] val R@10={recall_at_k(val_cand, gold, 10):.4f}  "
          f"R@{args.rerank_k}={recall_at_k(val_cand, gold, args.rerank_k):.4f}", flush=True)
    finished = (args.resumable and args.ckpt.exists()
                and not args.ckpt.with_name(args.ckpt.name + ".state").exists())
    if args.skip_train or finished:
        # a resumable run that already finished training only needs the scoring part
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        print(f"[resume] training finished, loaded {args.ckpt}", flush=True)
    elif args.resumable:
        train_resumable(args, model, tok, train, catalog_by_id, cand_train, device, evaluate)
    else:
        loader = DataLoader(GroupDataset(train, catalog_by_id, cand_train, args.n_neg, args.neg_depth,
                                         args.neg_skip),
                            batch_size=args.batch_size, shuffle=True, drop_last=True,
                            collate_fn=make_collate(tok, args.max_len),
                            generator=torch.Generator().manual_seed(42))
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total = len(loader) // args.accum * args.epochs
        sched = get_linear_schedule_with_warmup(optim, int(0.1 * total), total)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        best, best_state = -1.0, None
        for epoch in range(1, args.epochs + 1):
            model.train()
            running = 0.0
            optim.zero_grad()
            for step, enc in enumerate(tqdm(loader, desc=f"epoch {epoch}"), 1):
                enc = enc.to(device)
                with torch.autocast(device_type=device, enabled=device == "cuda"):
                    logits = model(**enc).logits.float().view(-1, group, N_REV)
                logits = aggregate(logits, args.agg)
                loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=device))
                scaler.scale(loss / args.accum).backward()
                if step % args.accum == 0:
                    scaler.step(optim)
                    scaler.update()
                    optim.zero_grad()
                    sched.step()
                running += loss.item()
            r10, _ = evaluate(args.eval_k or args.rerank_k)
            print(f"[epoch {epoch}] loss={running / len(loader):.4f}  val R@10={r10:.4f}"
                  + ("  *" if r10 > best else ""), flush=True)
            if r10 > best:
                best, best_state = r10, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, args.ckpt)
    if args.train_only:
        return

    _, val_s = evaluate(raw=raw_path("val"), parts=parts_dir("val"))
    if args.save_scores:
        np.save(f"{args.save_scores}_val.npy", val_s.astype(np.float32))
    val_ce = ranked(val_cand, val_s)
    scores = {w: recall_at_k(rrf([val_ce, val_cand], [1.0, w], top=10), gold, 10) for w in (0.0, 0.5, 1.0, 2.0)}
    for w, s in scores.items():
        print(f"[val] review-ce + {w} * bi-encoder (RRF)  R@10={s:.4f}")
    w_best = max(scores, key=scores.get)
    print(f"[best] w={w_best}  R@10={scores[w_best]:.4f}", flush=True)
    if args.val_only:
        return

    test_s = score_lists(model, tok, test, test_cand, catalog_by_id, device, args.max_len,
                         args.rerank_k, args.agg, args.score_bs, raw=raw_path("test"),
                         parts=parts_dir("test"))
    if args.save_scores:
        np.save(f"{args.save_scores}_test.npy", test_s.astype(np.float32))
    preds = rrf([ranked(test_cand, test_s), test_cand], [1.0, w_best], top=10)
    write_submission(args.submit, [t["query_id"] for t in test], preds, k=10)
    print(f"[save] {args.submit}")


if __name__ == "__main__":
    main()
