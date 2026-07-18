# Weights vs. Context: Fine-tuning vs. RAG on Agricultural Q&A

Does a language model answer better when it reads the relevant document in its
context (RAG), when it has internalized the domain through fine-tuning, or
when both are combined? This is a small-scale, controlled experiment built to
answer that question directly, using Gemma 2B and a real agricultural Q&A
dataset.

## The experiment

Four conditions, same test set, same model family:

| Condition | Model | Context |
|---|---|---|
| 1. Base | Gemma 2B, no fine-tuning | No document |
| 2. RAG | Gemma 2B, no fine-tuning | Retrieved document injected into prompt |
| 3. Fine-tuned | Gemma 2B + LoRA | No document |
| 4. Fine-tuned + RAG | Gemma 2B + LoRA | Retrieved document injected into prompt |

Retrieval in Conditions 2 and 4 is done with a real embedding model
(`all-MiniLM-L6-v2`) and a FAISS index over a held-out knowledge base — not a
hand-picked document. It's a simplified RAG setup (static knowledge base,
top-1 retrieval, no re-ranking or chunking), so it stands in for a full
production pipeline rather than being one.

## Dataset

[`KisanVaani/agriculture-qa-english-only`](https://huggingface.co/datasets/KisanVaani/agriculture-qa-english-only)
(22,615 rows). Only ~2,300 unique (question, answer) pairs exist once exact
duplicates are collapsed; near-duplicate answers are then clustered and each
cluster is assigned to exactly one of train, test, or the knowledge base —
never split across them. This prevents the fine-tuned model from ever seeing
knowledge-base or test content during training, and prevents RAG from
retrieving a near-duplicate of a test answer.

- **Train:** 788 samples (fine-tuning, Conditions 3 & 4)
- **Test:** 125 samples (evaluation, all four conditions)
- **Knowledge base:** ~780 samples (RAG retrieval, Conditions 2 & 4)

## Fine-tuning

LoRA (`r=64`, `alpha=128`) applied to all attention and MLP projection
matrices, Lion optimizer, cosine LR decay from 1e-4 to 1e-5 over 1200 steps
(~1.5 epochs on the 788-sample training set).

## Evaluation

Every response is scored for factual accuracy (0–10) against the reference
answer by an LLM judge (Gemini), with retry/backoff on rate limits and failed
samples excluded from the mean rather than silently zeroed.

## Results

| Condition | Mean | Std | n |
|---|---|---|---|
| 1. Base, no context | 5.61 | 2.46 | 125 |
| 2. Base + RAG document | 3.62 | 2.94 | 125 |
| 3. Fine-tuned, no context | 6.29 | 2.98 | 125 |
| 4. Fine-tuned + RAG document | 6.33 | 3.16 | 125 |

**Ranking: Condition 4 ≈ Condition 3 > Condition 1 > Condition 2.**

- **Fine-tuning produced a real, modest gain** (+0.68 over base, z ≈ 1.97 —
  right at the edge of significance).
- **RAG hurt the base model** (3.62 vs. 5.61, z ≈ 5.8) but had no effect on
  the fine-tuned model (6.33 vs. 6.29, z ≈ 0.1). The base model tends to trust
  whatever document it's handed, even when the retrieved document is only
  topically related rather than actually correct — so a plausible-but-wrong
  document actively misleads it. The fine-tuned model doesn't need to lean on
  the document, so a bad retrieval barely moves its answer.
- **Retrieval quality is structurally limited by design**: mean
  reference-vs-retrieved word overlap is only ~18%, a direct consequence of
  banning near-duplicates between the knowledge base and train/test (without
  that constraint, RAG would just retrieve the literal answer).

## Limitations

- Single training run, one random seed, one 2B-parameter model, one LLM judge.
- Retrieval is single-pass top-1 with no chunking or re-ranking, over a small
  (781-document) static knowledge base drawn from the same source/style as
  train and test.
- Only ~900 genuinely distinct facts exist in the underlying dataset, capping
  train/test/knowledge-base size well below a larger-scale comparison.

## Possible extensions

- Oracle-document and adversarial-document swaps to test whether the
  fine-tuned model actually reads injected context or just ignores it.
- Train with a mixed template (some examples using the context-injection
  format) to check whether Condition 4's flat result is a training-distribution
  artifact rather than a genuine "context doesn't matter" finding.
- Re-run with a different random seed to check ranking stability.
- Improve retrieval: chunking, re-ranking, a larger and disjoint knowledge base.

## Related work

- **RAFT** (Zhang et al., 2024) — trains models to use retrieved documents better
- **Self-RAG** (Asai et al., 2023) — teaches models when to retrieve vs. rely on weights
- **FLARE** (Jiang et al., 2023) — adaptive retrieval based on model uncertainty

## Requirements

`transformers`, `datasets`, `peft`, `lion-pytorch`, `sentence-transformers`,
`faiss-cpu`, `torch`, `seaborn`. Built and run in Google Colab (uses
`google.colab.userdata` for `HF_TOKEN` and `GEMINI_API` secrets).
