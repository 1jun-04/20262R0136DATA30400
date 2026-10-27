# Report outline — DATA304 Final Project

Template: ACM small (Overleaf).
Length cap: 8 pages, English.

## 1. Introduction (~0.5 page)
- Task: match 5 reviews to one of 50,000 products; metric Recall@10.
- Challenges:
  - 60% of catalog items are **unseen** in training → retrieval, not classification.
  - Reviews describe personal experience; metadata is spec-oriented → vocabulary mismatch.
  - `description` empty for 39.7% of catalog items → sparse signal for lexical matching.

## 2. Approach (~1.5 pages)
### 2.1 Overall framework (**figure required**)
Pipeline:
```
5 reviews ──► query encoder ──► dense top-100 ──┐
                                                 ├──► cross-encoder reranker ──► top-10
catalog ────► doc encoder ───► FAISS index ─────┘
```
Also show BM25 branch feeding into RRF fusion if that stays in final.

### 2.2 Representation
- Query: concatenate 5 reviews (truncate to 256 tokens).
- Document: concatenate `title | store | features | description`.
- Rationale for concat: single-vector search; per-review scoring tried as ablation.

### 2.3 Models
- BM25 (bm25s, k1=1.5, b=0.75).
- Bi-encoder: `sentence-transformers/all-MiniLM-L6-v2`, 384-dim; cosine == dot product on L2-normalized embeddings.
  - Model card confirms training on Reddit/StackExchange/MSMARCO/etc., **not fine-tuned on Amazon product data**.
- Reranker: same bi-encoder architecture, fine-tuned on this task with InfoNCE on hard negatives from stage-1 top-K.

### 2.4 Ensemble
Reciprocal Rank Fusion (RRF, k=60) over BM25 and dense rankings.

## 3. Training (~1.5 pages)
- Dataset: 20k train instances; last 2k held out as validation.
- Hard-negative mining: for each train (query, pos) pair, draw N candidates from BM25/dense top-K (excluding gold) → N negatives.
- Loss: InfoNCE with temperature τ=0.05, batch size 16, LR 2e-5, AdamW, 1-3 epochs.
- Reproducibility: `random`, `numpy`, `torch`, `torch.cuda` seeded to 42; cuDNN deterministic.

## 4. Experimental results (~2 pages)
### 4.1 Table
Method | Val Recall@10 | Kaggle Recall@10
---|---|---
Random | 0.0002 | 0.0002
BM25 | TBD | TBD
Dense (concat 5 reviews) | TBD | TBD
Dense + reranker (fine-tuned) | TBD | TBD
BM25 + Dense RRF | TBD | TBD
**Final** | TBD | TBD

### 4.2 Ablations
- Per-review max pooling vs concat.
- Varying `n_neg` {3, 7, 15}.
- Doc field ablations: title-only vs +features vs +description.
- Reranker candidate pool K ∈ {50, 100, 200}.

## 5. Case study & discussion (~1.5 pages)
### 5.1 Successful match
- Pick one query where final model ranked gold item at #1.
- Which keywords/phrases in reviews uniquely identify the product.

### 5.2 Failure case
- Pick one query where gold item was outside top-10 or ranked below a near-duplicate.
- Likely reason: multiple products share key terms; the discriminating detail is a product dimension or SKU-level feature.

### 5.3 Design-related discussion
> As a product-design observation grounded in the shower-curtain example in Figure 1,
> the tropical floral motif introduces warm, organically shaped color patches that
> psychologically evoke sunlight, foliage, and seaside imagery, which combines with
> the enclosed shower space to foster a relaxing bathroom atmosphere.

(Required by the project brief; placed inside the discussion section so it reads naturally.)

### 5.4 Methodological insights
- Why dense retrieval dominates BM25 here (semantic rather than lexical overlap).
- When learning-to-rank helps the most (ties among semantically-close items).
- Limitations: unseen catalog items; description absent for 40% of products; distant category confusions.

## 6. Conclusion (~0.3 page)
- Final method, best score, main takeaways, future directions (hard-neg curriculum, query re-weighting by rating).

## Appendix (optional)
- All run commands, exact pip freeze snapshot.

---

### Writing checklist
- [ ] Framework figure (section 2.1)
- [ ] Shower-curtain sentence present (section 5.3)
- [ ] BM25, dense, L2R each have a row in the results table
- [ ] Both a success and a failure case documented
- [ ] At most 8 pages; references on page 9+ allowed
- [ ] Repo URL + exact reproduction instructions in README.md
- [ ] seed_all(42) called at top of every entry script
