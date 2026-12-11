# Test-Time Learning for LLMs: a Small-Scale Reproduction

A model deployed in a new domain sees questions but no answers. Test-Time Learning (TLM, Hu et al., ICML 2025)
adapts the model to those unlabeled questions alone. This notebook reproduces the method at small scale and
asks the paper's central question:

> If a model is trained to find a domain's questions less surprising, do the correct answers to those
> questions also become more likely, even though no answer is ever used?

Paper: [arXiv:2505.20633](https://arxiv.org/abs/2505.20633). Official code:
[Fhujinwu/TLM](https://github.com/Fhujinwu/TLM).

## Method

1. **Input perplexity as the training signal.** For each unlabeled question $x$, TLM minimizes its
   log-perplexity $\log P(x;\Theta)$. As in the released code, the perplexity is computed over the whole prompt,
   including the chat template tokens.
2. **Sample Efficient Learning (SEL).** Each question gets a weight
   $S(x)=\lambda\cdot\exp[\log P(x)-\log P_0]\cdot\mathbb{1}\{P(x)>P_0\}$, with $\lambda=0.1$ and $P_0=e^3$.
   Questions the model already finds easy are skipped. Above the threshold the weight grows in proportion to the
   perplexity, that is, exponentially in the log-perplexity, so surprising questions count more.
   $S(x)$ is computed once with the original model and treated as a constant, as in the released code.
3. **LoRA on two matrices.** Only rank-8 adapters on $W_q$ and $W_v$ are trained (2.3M parameters, 0.07% of the
   model), which is meant to limit forgetting. Adam, batch size 1, one pass over the questions, learning rate
   5e-5 with a cosine schedule and 10% warm-up, gradient-norm clipping at 1.0.
4. **Step-size sweep.** TLM is rerun from the original model at 2e-5 and 1e-4 to see how much the outcome
   depends on the learning rate.

**Data.** The agriculture split of the paper's AdaptEval benchmark (DomainBench):
- 500 questions form the unlabeled test stream. Their reference answers are kept aside for evaluation only.
- 200 further same-domain question-answer pairs are never touched.
- 100 general instructions (Alpaca-GPT4) are a control for forgetting.

**Model.** Llama-3.2-3B-Instruct, the smallest model in the paper (Unsloth's community re-upload), in fp16 on a
free Colab T4 GPU.

**Evaluation.**
- Input perplexity of the 500 test questions (the quantity TLM optimizes).
- Output perplexity of their hidden reference answers, of the 200 unseen pairs, and of the general control.
- ROUGE-Lsum of 32 generated answers (greedy decoding, at most 64 new tokens).

## Results

Notebook: `test_time_learning_agriculture.ipynb`. One pass over the 500 questions took 65 seconds on a T4.

| Metric | Original model | After TLM | Change |
|---|---|---|---|
| Input perplexity: test questions (trained on) | 228.3 | 11.3 | -95.1% |
| Output perplexity: their hidden answers | 24.6 | 16.7 | -32.4% |
| Output perplexity: unseen agricultural pairs | 41.6 | 26.2 | -37.1% |
| Output perplexity: general instructions (control) | 4.77 | 4.03 | -15.5% |
| ROUGE-Lsum on 32 generated answers | 0.180 | 0.156 | -13.3% |

**Step size.** Change in perplexity relative to the original model:

| Learning rate | Questions (trained on) | Hidden answers | Unseen pairs | General control |
|---|---|---|---|---|
| 2e-5 | -94.0% | -17.7% | -20.0% | -9.3% |
| 5e-5 (paper) | -95.1% | -32.4% | -37.1% | -15.5% |
| 1e-4 | -95.7% | -44.0% | -49.6% | -21.0% |

**SEL selected every question.** All 500 questions had an input perplexity above $P_0=e^3\approx20$ (the lowest
was 20.3), so no question was skipped. Weights ranged from 0.10 to 11.4, and the largest went to misspelled or
oddly phrased questions, such as "how did seed drill helped farmres" (perplexity 2,285).

## What this shows

- **The paper's central claim holds here.** Training only on the questions made their hidden answers 32% less
  perplexing, and the effect extended to same-domain pairs the model never saw (37%).
- **No sign of forgetting within this sweep.** Perplexity on general instructions fell rather than rose, and
  larger step sizes up to 1e-4 improved every perplexity further. The sweep measures perplexities only, so
  whether the generated answers stay good at larger steps is not checked.
- **Part of the gain is not specific to agriculture.** The general control improved too (-15.5%, and more at
  larger step sizes), and during training the perplexity drops early on questions not yet trained on. A likely
  reason is that the adapter also learns the prompt format, since the official template has no system message.
  The agriculture answers improved about twice as much as the control, so a domain-specific part remains, but
  the notebook does not separate the two effects.
- **Lower answer perplexity did not mean better generated answers.** ROUGE-Lsum on 32 answers fell slightly, and
  the examples in the notebook show answers in almost the same long style as before. With 32 short reference
  answers and a 64-token cap, this signal is noisy, but it is a reminder that perplexity of a reference answer
  is a proxy, not answer quality.
- **Perplexity measures surprise in wording as well as content.** Since the highest SEL weights went to
  misspelled questions, the weighting rewards unusual phrasing as much as unfamiliar knowledge. Gradient
  clipping bounds how far any single question can move the model.

## How to run

1. Open `test_time_learning_agriculture.ipynb` in Google Colab with a GPU runtime (a T4 is enough).
2. Run all cells. The model and data download automatically, and no API keys are needed.
3. Settings are in the first cell. `USE_SEL = False` runs the "without SEL" ablation (every question, weight 1),
   and `SWEEP_LRS` sets the learning rates for the step-size section.

The full notebook takes about 10 minutes: about 1 minute per evaluation, 1 minute for the main TLM pass, and
about 2 minutes per extra learning rate.

## Differences from the paper

To fit a short demo on a free GPU: a community re-upload of Llama-3.2-3B-Instruct, 500 instead of 5,000 test
questions, fp16 instead of bf16 weights, and generation capped at 64 instead of 512 tokens. The prompt format,
loss, LoRA setup, $\lambda$, $P_0$, learning rate, schedule and gradient clipping follow the paper and its released
code. For this model on Agriculture the paper reports ROUGE-Lsum rising from 0.085 to 0.169 (Table 2), on
5,000 samples with answers up to 512 tokens, so those numbers are not directly comparable with the ones here.

## Limitations

- One model, one domain, one seed, and one run per learning rate.
- Answer quality is measured only by ROUGE-Lsum on 32 answers. There is no human or LLM-judge evaluation.
- Parts of the paper are not covered: the comparison with entropy-minimization methods (Tent, EATA, COME), the
  benefit of SEL (no question was skipped, and the `USE_SEL = False` ablation is not run), LoRA versus updating
  all parameters, and the online setting.
- Output perplexity of a reference answer shows how likely the model finds it, not whether it would generate it.
- Input perplexity includes the chat template tokens, as in the released code, so part of what is minimized is
  not the question itself.
- $S(x)$ is computed once with the original model and not updated during adaptation.

## Related work

- Hu et al. (2025), *Test-Time Learning for Large Language Models* (ICML): the method reproduced here.
- Sun et al. (2020), *Test-Time Training with Self-Supervision for Generalization under Distribution Shifts*
  (ICML): test-time training with a self-supervised task.
- Wang et al. (2021), *Tent: Fully Test-Time Adaptation by Entropy Minimization* (ICLR): adaptation to unlabeled
  test data by minimizing prediction entropy.
- Hardt and Sun (2024), *Test-Time Training on Nearest Neighbors for Large Language Models* (ICLR): fine-tuning
  on retrieved neighbors of each test input.
- Hu et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR): the adapters used for the
  updates.
