# Experiment log

Validation = last 2,000 training instances (held out from all training).
Kaggle = public leaderboard Recall@10. Val and Kaggle have agreed within
0.01-0.015 on every submitted run (Kaggle slightly higher).

## Current best

`submissions/2022320302_final.csv` = **v58**, Kaggle **0.78124** (val 0.7645, 5-fold CV).
Pipeline: fine-tuned MiniLM bi-encoder -> top-200 candidates -> four per-review
cross-encoders (review7 = DeBERTa-v3-base, review3, review5, review2)
-> learned fusion (logistic regression on per-query z-scored logits, log ranks,
per-review max/min/std and the bi-encoder rank; see rounds 12-13 below).

Previous best: **v51**, Kaggle 0.77701 (val 0.7575), the same fusion on the top-100
with review1 as a fifth model.

Previous best: **v44**, Kaggle 0.74498 (val 0.7320).
Pipeline: fine-tuned MiniLM bi-encoder (512 tokens, concat + 0.5 x per-review max)
-> top-200 candidates -> three per-review cross-encoders
(ms-marco-MiniLM-L-12-v2, mean of 5 review-product logits):
review3 (384-token pairs, 7 negatives from the top-100, 2 epochs),
review5 (as review3 with 512-token pairs) and
review2 (256-token pairs, 5 negatives from the top-50, 3 epochs)
-> RRF(review3 x 1, review5 x 1, review2 x 0.5, bi-encoder x 1).

## Results

| Run | Description | Val R@10 | Kaggle |
|---|---|---|---|
| bm25 | BM25 (bm25s) on title+store+features+description | 0.1755 | - |
| dense | all-MiniLM-L6-v2, 5 reviews concatenated | 0.3235 | - |
| dense_multi | per-review encoding, max similarity | 0.3325 | - |
| bm25_dense_rrf | RRF of BM25 and dense | - | 0.33376 |
| finetuned (v1) | bi-encoder fine-tuned, 7 hard negatives, 3 ep | 0.5575 | - |
| v1_e3_fused | v1 + concat/max fusion + BM25 RRF | 0.5890 | - |
| v2_e5_fused | 5 epochs (best ep 3) + fusion | 0.5990 | - |
| v3_e5_neg15_fused | 15 negatives, batch 16 | 0.5945 | - |
| v4_ens3_fused | sum of v1+v2+v3 scores | 0.5975 | - |
| v5_cross | cross-encoder L6 rerank top-30, RRF with bi-encoder | 0.6290 | **0.64447** |
| v6_aug_fused | query augmentation (shuffle/drop/single review) | 0.5930 | - |
| v7_excl_cat_ce | exclude training products + category + CE | 0.7275 | 0.34978 |
| v8_cat_ce | category + CE (no exclusion) | 0.6275 | - |
| v9_ce_l6_k50 | CE L6, 3 ep, 11 negatives, rerank top-50 | 0.6305 | - |
| v10_ce_l12_k50 | CE L12, 2 ep, 7 negatives, rerank top-50 | 0.6400 | **0.65162** |

Candidate recall of the stage-2 lists (cand_ft): R@30 0.750, R@50 0.8175, R@100 0.8935.

### Round 1-3 (scripts/auto_round{1,2,3}.sh)

Columns: bi-encoder alone / + per-review max + BM25 (stage 2) / + cross-encoder RRF (final).
"v10 CE" = cross_v10.pt (L12, 384 tokens) used without retraining.

| Run | Description | Bi | Stage 2 | Final |
|---|---|---|---|---|
| v2 + v10 CE | single-model baseline | 0.5575 | 0.5990 | 0.6390 |
| ance | negatives re-mined by the fine-tuned models (cand_ft) | 0.5590 | 0.5835 | 0.6105 |
| ance_s3 | same, skip the top-3 candidates | 0.5665 | 0.5935 | 0.6225 |
| long + v10 CE (v11) | bi-encoder max length 256 -> 512 | 0.6145 | 0.6300 | 0.6580 |
| kd | distillation from a cross-fitted CE teacher | 0.5545 | 0.5720 | 0.5900 |
| long + CE512 (v12) | CE retrained on long candidates, 512 tokens | - | 0.6300 | 0.6685 |
| v13 | v12 + v10 CE (weighted RRF of two CEs) | - | 0.6300 | 0.6770 (Kaggle **0.69060**, best) |
| st + CE512 (v14) | self-training: + 2,953 pseudo-labelled val/test queries | 0.6205 | 0.6390 | 0.6710 (Kaggle 0.68466) |
| st + v10 CE | same candidates, v10 CE | - | 0.6390 | 0.6630 |
| st + CE512-st (v15) | CE also trained with the pseudo-labels | - | 0.6390 | 0.6710 |
| v16 | st candidates, RRF of CE512-st, CE512, v10 CE (1 / 0.5 / 0.5) + bi (1) | - | 0.6390 | **0.6780** (Kaggle **0.68868**) |
| v17 | st bi-encoder retrained on all 20k + test pseudo-labels, CE512, w=0.5 | - | - | (no val; Kaggle 0.68063) |

Kaggle check of round 3-5: v13 (no self-training) 0.69060 > v16 0.68868;
v17 (full retrain) 0.68063 < v14 0.68466. Self-training and full retraining
did not carry over to the leaderboard; the differences (0.2-0.4 pt) are close
to the noise level of a ~10k-query public split.

Ensembles help only when the cross-encoders differ (384- vs 512-token
training); the two 512-token CEs fused together stay at 0.67-0.675. Candidate
recall of cand_st: R@50 0.8480 (cand_long 0.8440, cand_ft 0.8175).

Length statistics (MiniLM tokenizer): 54% of products and 71% of 5-review
queries exceed 256 tokens; at 256, 29% of product tokens and 51% of query
tokens were cut. Longer inputs are the largest gain of this round.

Re-mined negatives and distillation both hurt. Both draw negatives from the
fine-tuned models' top-50, which contains near-duplicates of the gold product
(variants, bundles); skipping the top-3 reduces the loss, consistent with
false negatives. KD also lowered R@50 (0.8175 -> 0.7970).

Pseudo-labels (src/pseudo.py): top-1 of the pipeline when the CE softmax
p(top-1) >= 0.6 and the fused top-1 agrees with the CE top-1. Validation
precision 0.854 at 15.1% coverage (13.3% of test queries). Validation queries
are pseudo-labelled exactly like test queries; their gold labels are only
used to pick the threshold.

## Findings

1. **Lexical vs dense.** BM25 0.18 vs dense 0.32. Reviews describe experience,
   catalog text describes specifications; little token overlap. BM25 still adds
   about +1 pt after fine-tuning (exact brand / model tokens).
2. **Query construction.** Concat captures the overall picture, per-review max
   captures one informative review. After fine-tuning, max alone drops (0.48),
   but concat + 0.5 x max beats concat alone (0.5575 -> 0.585): complementary.
3. **Fine-tuning with hard negatives** is the largest single gain (+23 pt).
   Gains saturate after 2-3 epochs. More negatives at a smaller batch size
   (15 neg / batch 16) is worse than 7 neg / batch 32: in-batch negatives matter.
4. **Cross-encoder.** Alone it roughly matches the bi-encoder (0.59-0.61), but
   fusing the two rankings adds +3-4 pt: the two models make different errors.
   Larger CE (L6 -> L12) helps (+1 pt). Ceiling: 18% of queries have no gold in top-50.
5. **Excluding training products (v7).** Val jumped to 0.7275 because, by
   construction, a val query can never target another training product. On
   Kaggle the score fell to 0.35, which implies about 53% of test targets ARE
   training products. Lesson: the val split could not reveal the test target
   distribution; an assumption that looks free on val was wrong on test.
6. **Review memory (src/memory.py).** Adding similarity between new reviews and
   the stored reviews of training products (simulated: 3 query reviews / 2 memory
   reviews) did not help: seen 0.481 -> 0.487, unseen 0.600 -> 0.584, overall down.
   Reviews of the same product are not similar enough to each other.
7. **Category agreement (src/category.py).** TF-IDF + LR classifiers (doc acc
   0.79, query acc 0.66, top-5 0.90). +1.4 pt only together with exclusion; no gain otherwise.
8. **No gain:** longer training, query augmentation, ensembling bi-encoders that
   share the same base model and negatives.

### Round 6-7 (scripts/auto_round6.sh, auto_round6b.sh, auto_round7.sh)

All on cand_long (512-token bi-encoder candidates, top-50), val R@10.

| Run | Description | Val |
|---|---|---|
| v5 L6 CE + bi | old L6 CE (384) | 0.6490 |
| v9 L6 CE + bi | old L6 CE (384) | 0.6525 |
| v18 | 4-CE ensemble (512, v10, v5, v9) | 0.6770 (= v13, not submitted) |
| review CE alone | **per-review CE** (src/review_ce.py): each review paired with the product separately, mean of 5 logits, L12, 256 tokens, 5 negatives, 2 epochs | **0.6870** |
| v19 | review CE + bi (RRF, w=0.5) | **0.7060** |
| v20 / v21 | + 512 / v10 / v5 / v9 CEs (grid picks weight 0 for all of them) | 0.7060 (same as v19) |
| review CE2 alone | same, 3 epochs (0.6715 / 0.6835 / 0.6940) | 0.6940 |
| v23 | review CE2 + bi (w=0.5) | 0.7025 |
| v24 | review CE + review CE2 + bi (1 / 1 / 1) | 0.7055 |
| v25 | review CE2 on the top-100 (R@100 0.912) + bi | 0.7045 |

The per-review CE is the largest reranking gain: concatenated 5-review inputs are
truncated even at 512 tokens, while single reviews (median 63 tokens) fit with
the product text. Old CEs no longer add to it.

Memory: scoring is chunked (RAM bounded); GPU processes are capped with
--vram-frac (other apps hold ~3 GB of the 12 GB card). Batch 4 groups x 6 docs x 5
reviews at 256 tokens peaked near 8 GB reserved without a cap.

A third epoch improves the per-review CE alone (+0.7 pt) but not after fusion
with the bi-encoder; the fused scores of v19 / v23 / v24 / v25 lie within
0.35 pt (about 7 of 2,000 val queries), below the noise level. Reranking the
top-100 instead of the top-50 raises the candidate ceiling (R@100 0.912 vs
R@50 0.844) but does not raise R@10: the extra candidates rarely reach the top 10.
Kaggle: v19 0.71860, v24 0.72252, **v25 0.73199** (new best; final = v25).
On the leaderboard the top-100 reranking helps (+1.3 pt over v19) although val
shows no gain, so val differences below ~0.5 pt should not drive choices.
Round 8 (scripts/auto_round8.sh), top-100: first review CE + bi (v26) val 0.7045;
both review CEs + bi (v27, weights CE2 1 / CE1 0.5 / bi 0.5) val **0.7090**
(best val so far). Kaggle: v26 0.72837, v27 0.72806, both below v25 (0.73199);
final stays v25. Among v19-v27 the val and Kaggle orderings disagree; all lie
within ~1.3 pt, and differences of a few tenths are within the noise of both splits.

### Round 9 (scripts/auto_round9.sh, 9b), top-100 reranking

| Run | Description | Val R@10 | Kaggle |
|---|---|---|---|
| v28 b0.02 / b0.05 | v25 + small bonus for training-set products (0.02 / 0.05 x 1/61) | (not measurable) | - |
| review3 (v29) | per-review CE, 384-token pairs, 7 negatives from ranks 1-100, + bi w=0.5 | **0.7250** | 0.73219 |
| v30 | review3 1 + review2 0.5 + bi 0.5 | 0.7260 | **0.74055** |
| v31 | review3 1 + review1 0.5 + bi 0.5 | 0.7280 | 0.73864 |
| v32 | review3 with max / logsumexp / top-m pooling | mean stays best (= v29) | - |
| review4 | as review3, negatives skip ranks 1-3 | 0.7165 | - |

- Longer review-product pairs plus negatives drawn from the full reranking depth give
  +2 pt on val over v25, the first val gain clearly above noise since round 6.
- No val target appears among the other training products (each product occurs once in
  train), so a training-product prior can only be checked on Kaggle.
- Skipping the top-3 ranks for negatives lowers val by 0.85 pt: the closest candidates
  are still useful negatives for the cross-encoder.
- On Kaggle the single review3 model gains only +0.2 pt over v25; combining it with the
  older review CE adds another +0.8 pt, so the models are complementary.

### Rounds 10-11 (scripts/auto_round10*.sh, auto_round11.sh)

| Run | Description | Val R@10 | Kaggle |
|---|---|---|---|
| review5 (v37) | as review3, 512-token pairs (batch 1 x 4 accumulation) | 0.7275 | - |
| review6 (v40) | as review3, MiniLM-L6 base | 0.7060 | - |
| v38 | review5 + review3 + bi | 0.7300 | - |
| v39 | review3 1 + review5 1 + review2 0.5 + bi 1 (top-100) | 0.7300 | 0.74086 |
| v45 | learned fusion (logistic regression, 5-fold CV on val) of review3/2/1 + bi | 0.7300 (CV) | - |
| v42 | v30 weights on the top-200 | 0.7260 | - |
| v43 | learned fusion on the top-200 | 0.7295 (CV) | - |
| v44 | v39 weights on the top-200 | 0.7320 | **0.74498** |
| v46 | v30 with RRF constant k=5 instead of 60 | 0.7320 | 0.74086 |

- Top-200: the bi-encoder ranks are extended to depth 200 and only ranks 101-200 are
  scored (the first 100 are unchanged). 3.8% of val gold lies in ranks 101-200; val barely
  moves, but Kaggle gains +0.4 pt over the same ensemble on the top-100 (v39 -> v44),
  as for the top-50 -> top-100 step.
- The smaller L6 reranker is weaker and gets weight 0 in every ensemble.
- RRF constant: val varies non-monotonically with k (5: 0.7320, 10: 0.7265, 20: 0.7240,
  60: 0.7260); Kaggle gain of k=5 over v30 is +0.03 pt, i.e. noise.
- Learned fusion matches the best RRF on val (0.7300) but adds no clear gain.
- Scoring speed-up: pairs are scored in length order and the next batch is tokenized
  while the GPU runs (1.6x faster, identical scores).

## Round 12: DeBERTa-v3-base review cross-encoder

review7: per-review cross-encoder initialised from `microsoft/deberta-v3-base`
(general-domain pretraining only), 384-token pairs, 7 negatives from the top-100,
batch 1 x 4 accumulation, bf16, gradient checkpointing, 2 epochs (about 7.5 h).

| Run | Description | Val R@10 | Kaggle |
|---|---|---|---|
| v47 | review7 alone + bi-encoder RRF (w=0.5), top-100 | 0.7505 | - |
| v48 | RRF review7, review3, review2 | 0.7540 | - |
| v50 | RRF review7, review3, review5, review2 | 0.7540 | - |
| v52 | top-200, RRF review3, review7 (first 100 only), review5, review2 | 0.7500 | - |
| v53 | top-200, RRF review7 (first 100 only), review5 | 0.7545 | - |
| v51 | learned fusion, review7 + review3/5/2/1, top-100 | **0.7575** | **0.77701** |

- A larger, differently pretrained reranker gives the biggest single gain so far
  (+2.3 pt val over the best MiniLM review cross-encoder).
- With review7 in the pool, RRF gives the MiniLM models little weight, but the
  learned fusion still uses them: +0.3 pt val over the best RRF and +3.2 pt Kaggle
  over v44.

## Round 13: review7 on the top-200

Ranks 101-200 scored with review7 and appended to its top-100 scores (raw
per-review logits as well, so the learned fusion can use them).

| Run | Description | Val R@10 | Kaggle |
|---|---|---|---|
| v55 | top-200, review7 + bi-encoder RRF | 0.7545 | - |
| v56 | top-200, RRF review7, review2, bi-encoder (= v57) | 0.7595 | - |
| v58 | top-200, learned fusion, review7/3/5/2 | **0.7645** | **0.78124** |
| v59 | top-100, learned fusion, review7/3/5/2 (v51 without review1) | 0.7585 | - |
| v60 | v51 with gradient boosting instead of logistic regression | 0.7455 | - |

- The top-200 now also helps on val (+0.6 pt for the learned fusion, v59 -> v58).
- Logistic regression beats gradient boosting by 1.2 pt.

## After round 13: fusion features and test-time adjustments

- Stage-1 recall of the top-200 (cand_ext) on val: R@50 0.844, R@100 0.912,
  R@150 0.938, R@200 0.950. Most of the remaining loss is in the reranking.
- Extra fusion features (`src/extra_feats.py`): bi-encoder cosines (concat, max over
  reviews) and BM25 scores of the candidates. No val gain (0.7615-0.7635 vs 0.7645),
  also with C = 0.1 / 10.
- Training-query similarity (cosine between a test query and the training query of a
  candidate that is a training product): the distribution of the maximum is almost the
  same on val (where it is never the gold) and test, so it carries little signal.
- Every training product occurs in exactly one training instance. Assuming the same
  inside the test set, `src/unique_cap.py` caps each product's fused probability
  summed over all test queries at 1 (Sinkhorn style). Val (2,000 queries) is too
  sparse for the cap to change anything; on test it changes the top-10 set of 19% of
  queries -> v61, Kaggle only.
- Training-product prior on the fusion probabilities: odds x 1.76 for training
  products, the ratio implied by 53% of test targets being training products while
  39% of the top-200 candidates are (v62; with the cap: v63). v62 puts a training
  product at rank 1 for 52.7% of test queries (v58: 44.0%).
- DeBERTa-v3-large does not fit in the 70% VRAM cap (OOM in training, also with frozen
  embeddings).

## Training reviews of candidate products (`src/memory_prior.py`)

A product's reviews cluster in time (median spread within a training instance:
1.7 years, data span 2000-2023). For a test query whose target is a training product,
that product's training reviews are five more reviews of the same product.
Proxy on val: the 5 reviews of a query are split into a 3-review query and a 2-review
"training instance" of the gold (in 53% of the queries); other training products in
the list get 2 of their training reviews.

- Among training products in the top-200, gold vs. others: AUC 0.798 for the
  query-memory cosine and 0.817 for the time gap of the median timestamps
  (median gap 0.47 vs 2.43 years).
- Logistic model on [logit(v58 prob), is-training-product, relative cosine, log time
  gap], 5-fold CV on the proxy: R@10 0.7645 -> **0.8040** (gold is a training
  product: 0.757 -> 0.833; not: 0.773 -> 0.771).
- Test: v67 uses all 5 + 5 reviews (rank 1 is a training product for 53.7% of
  queries), v68 matches the proxy (3 + 2 reviews, 50.6%). **v67: Kaggle 0.82354.**
- Six memory features (joined-text cosine, max cosine over review pairs, log gap of
  median times, log smallest gap between two reviews, share of query reviews inside
  the memory's time span, |mean rating difference|): proxy R@10 **0.8230**
  (gold is a training product 0.757 -> 0.864, not 0.773 -> 0.777). Gradient boosting
  instead of logistic regression: 0.8180.
- With all 5 + 5 reviews on test, the max / min features shift (25 review pairs
  instead of 6) and rank 1 becomes a training product for 62% of queries (v69 full).
  Matching the proxy: one random 3 + 2 subset (v69 matched, 51%) or the mean score over
  8 random subsets (v70, 49%).
- Kaggle: v70 0.83361, **v69 full 0.83714** (current best). Using all reviews beats
  matching the proxy distribution, and the larger share of training products at rank 1
  does not hurt, so the 53% estimate (from v7, an early weak model) may be low.
  Follow-ups on v69 full: extra bonus for training products (+0.5 -> v71, rank 1
  training product 69%; +1.0 -> v72, 75%) and the one-target-per-product cap (v73).
- Kaggle: v71 (+0.5) lower than v69 full; **v73 (cap) 0.83935** (current best), so the
  test set also seems to contain each product at most once. Variants of the cap:
  sharper / softer probabilities (P^1.5 -> v74, P^0.7 -> v75) and a small penalty for
  training products before the cap (-0.3 -> v76).

## Not done yet

- Larger bi-encoder (all-mpnet-base-v2): needs > 12 GB VRAM at batch 32; GradCache
  or a cloud GPU required.
- Success / failure case study and error-type statistics (required in the report).
- Kaggle scores of v11-v17 (to be submitted together).
- Second self-training iteration (pseudo-labels from v16).
