# Selective Context Distillation

Retrieval puts new facts in a model's context, but not every retrieved document is worth keeping. In an earlier
experiment ([`weights-vs-context`](../weights-vs-context)), a retrieved document lowered Gemma 2B's judge score
from 5.61 to 3.62, because many documents were only topically related to the question.

This experiment asks whether the model's own inconsistency can decide **what** to move into its weights:

> When the model's answer without context disagrees with its answer given a retrieved document, and the document
> is reliable and supports the new answer, is that disagreement a good enough signal to choose training data,
> with no gold labels at all?

## Method

1. **Gap detection.** For each of the 788 training questions, Gemma 2B answers once without context and once
   with the top retrieved document (greedy decoding). The second answer comes from a *teacher prompt* that asks
   for a direct answer that does not mention the document, or `NOT RELEVANT` if the document is off-topic. That
   answer becomes a training target for a model that will not see the document, so it must not refer to one.
   Gold answers are never used.
2. **Gating.** A question counts as a knowledge gap only if
   - the retrieved document is relevant (cosine similarity to the question) and the model does not decline it,
   - the other top-3 documents do not contradict it (NLI),
   - the document does not contradict the RAG answer (NLI faithfulness check),
   - the RAG answer is a usable target (it does not refer to "the document"), and
   - at least one sentence of the RAG answer is contradicted by the no-context answer (sentence-level NLI, as a
     stand-in for individual claims).

   Two details matter here. NLI reads a real answer against "the document does not mention this" as a
   contradiction, so answers that decline the document are treated as an unreliable premise, not as a gap. And
   comparing whole answers is too coarse, because two long answers that differ in one fact are usually rated
   neutral as a whole.
3. **Selective distillation.** LoRA fine-tuning on the gap set only. The target is the model's own RAG answer
   and the prompt contains **no document**, so the knowledge has to end up in the weights.
4. **Controls.**
   - *Ungated distillation*: the same training on all usable RAG answers.
   - *Random subset*: a random set of usable RAG answers of the same size as the gap set.
5. **Evaluation.** 125 held-out test questions, answered with and without RAG and scored 0 to 10 for factual
   accuracy by an LLM judge. Two judges (`gemini-3.1-flash-lite` and `gemini-3.5-flash-lite`) split the
   questions by index, and each question goes to the same judge in every condition. Every comparison is
   therefore made by one judge on the same question, and comparisons use paired z-scores. Each comparison is
   also repeated separately for each judge, as an agreement check.

**Data.** `KisanVaani/agriculture-qa-english-only`, split into 788 train / 125 test / 781 knowledge-base
documents. Near-duplicate answers are grouped into clusters and each cluster goes to exactly one split, so
retrieval can never return a copy of a test answer. The split code is the same as in `weights-vs-context`, so
both experiments use identical data.

**Setup.** Gemma 2B (`unsloth/gemma-2-2b-it`), LoRA r=64 / alpha=128 on all attention and MLP projections,
Lion optimizer, cosine learning-rate decay, about 1.5 passes over each training set, `all-MiniLM-L6-v2` + FAISS
retrieval, and `cross-encoder/nli-deberta-v3-base` for the NLI checks. Every condition is trained the same way.

### Hypotheses (fixed before running)

- **H1.** Selective distillation scores at least as well as ungated distillation while using far fewer examples.
- **H2.** Selective distillation beats a random subset of the same size, so the selection matters and not just
  the smaller amount of data.
- **H3.** After selective distillation, adding a retrieved document does not lower the score, unlike for the
  base model.

## Results: agricultural Q&A

Notebook: `selective_context_distillation_agriculture.ipynb`. Every training question ends up in exactly one
category, in the order the checks are applied:

| Category | Training questions |
|---|---|
| The model declined the retrieved document as off-topic | 341 (43%) |
| Unreliable retrieval (low similarity, or other documents contradict it) | 82 |
| Unusable target (mentions the document, or under 5 words) | 23 |
| RAG answer contradicted by its own document | 12 |
| Consistent (no sentence contradicted) | 322 |
| **Gap: a claim in the RAG answer contradicts the no-context answer** | **8** |

Of the 330 pairs that were usable, reliable and faithful, only **8 (2.4%)** contained a sentence that
contradicted the model's own no-context answer. Comparing whole answers found the same 8, so the scarcity is not
an artefact of the sentence split.

**Hand check of the 8 gaps** (notebook section 8 shows each one with its document):

| Question | No-context answer vs. answer with the document | Real error in the model's belief? |
|---|---|---|
| Is cross-pollination necessary for mango trees? | "essential, mangoes are self-incompatible" vs. "not strictly necessary"; the document says most varieties self-pollinate | Yes |
| Managing Moko disease in banana | attributes it to *Fusarium* (Moko is bacterial, caused by *Ralstonia solanacearum*); the document gives the correct management | Yes |
| Farmyard manure and compost at the same time? | "not recommended" vs. "a good practice"; the document supports using both | Yes |
| Storing harvested mangoes | "refrigerate" vs. "about 10°C and high humidity", as in the document | Yes |
| Watering citrus trees | "young trees every 1 to 2 days" vs. "deeply and less often"; the document is about soil pH, so the answer did not come from it | No |
| How armyworms spread | the document is about insecticides on cassava, so the answer did not come from it | No |
| Spacing for planting beans | 12 to 18 inches between rows vs. 2 to 4 inches within a row: different distances, not a conflict | No |
| Fertilization regimen for chili peppers | "depends on soil, climate and variety" does not contradict a detailed plan (NLI error) | No |

So 4 of the 8 are real errors in what the model believed, each backed by a relevant document.

With only 8 gaps there is too little to train on, so **H1 and H2 could not be tested** on this dataset, and the
notebook skips training and evaluation.

**What this shows.** For Gemma 2B on agricultural advice, disagreement between what the model says without
context and what it says with a retrieved document mostly comes from the premise: the model rejected 43% of the
documents as off-topic. Real conflicts with its own beliefs are rare (2.4% of usable pairs), but when the
detector fires, half of the cases (4 of 8) are genuine errors in what the model believes. Advice-style answers
are also broad enough that a document seldom contradicts them outright. A method that learns from inconsistency
therefore has to check the premise first, and it needs data where the model holds specific wrong beliefs.

**Next dataset.** TRACK's WIKI set (Feng et al., 2026), where knowledge probing identifies facts a model does
not reliably know and the injected facts are correct, or long-tail entity questions such as PopQA (Mallen et
al., 2023). Both have short answers, so they can be scored by exact match without an LLM judge. Because facts
about one entity do not transfer to another, the evaluation will test reworded questions about the distilled
facts rather than held-out questions.

## How to run

1. Open `selective_context_distillation_agriculture.ipynb` in Google Colab with a GPU runtime (a T4 is enough).
2. Add two Colab secrets, `HF_TOKEN` (Hugging Face, with access to Gemma) and `GEMINI_API` (Gemini API key for
   the judge), and turn on notebook access for both.
3. Run all cells. Every stage is saved to `MyDrive/selective-context-distillation/`, so after a disconnect you
   can re-run from the top and finished stages are skipped. The notebook refuses to start if that folder holds
   results from a different configuration.
4. If the gap set is smaller than `min_gap_set` (30), training and evaluation are skipped.
5. Judging uses at most about 441 calls per judge model, within the free tier's 500 requests per day per model.
   If a quota runs out, the notebook stops with a message; run it again after the reset (midnight Pacific time)
   and it continues where it stopped.
6. Read the 10 sampled gaps in section 8 and record your verdicts in `manual_check`.

## Limitations

- Claims are approximated by sentences, and the premise for each check is the whole no-context answer.
- Declines and references to the document are detected with a short list of phrases, which can miss some
  wordings.
- A general-domain NLI model judges agricultural text, so the hand check is the real estimate of gap precision.
- One model, one seed, and a dataset with only about 900 distinct facts.
- The hand check of the 8 gaps is one person's reading, and 8 cases are too few for a precise estimate.
- The faithfulness check only requires that the document does not contradict the RAG answer. When the document
  is off-topic but the model answers anyway instead of declining, the answer passes without being grounded in
  the document (2 of the 8 gaps). A claim-level entailment check against the document would catch these.
- The two judges are from the same family (3.5 Flash-Lite is built on 3.1 Flash-Lite) and each scores about half
  of the questions.
- Targets are the model's own RAG answers, so the method is limited by what the model writes with the document
  in front of it.
- Judge versions change over time, so compare conditions within one run rather than against scores from other
  experiments.

## Possible extensions

- Extract atomic facts with an LLM instead of splitting sentences.
- Have the model reason from the retrieved fact as an explicit premise, so a disagreement can be traced to an
  unreliable premise, a broken reasoning step, or a wrong belief.
- Repeat with several seeds and a second judge on every question.

## Related work

- Askell et al. (2021), *A General Language Assistant as a Laboratory for Alignment*: introduced context
  distillation.
- Snell, Klein and Zhong (2022), *Learning by Distilling Context*.
- Kujanpää et al. (2025), *Efficient Knowledge Injection in LLMs via Self-Distillation* (prompt distillation).
- Laban et al. (2022), *SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization*.
- Mallen et al. (2023), *When Not to Trust Language Models: Investigating Effectiveness of Parametric and
  Non-Parametric Memories* (PopQA).
- Feng et al. (2026), *Tracking the Limits of Knowledge Propagation: How LLMs Fail at Multi-Step Reasoning with
  Conflicting Knowledge* (TRACK).
- Min et al. (2023), *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text
  Generation*.
- Akyürek et al. (2024), *Deductive Closure Training of Language Models for Coherence, Accuracy, and
  Updatability*.
