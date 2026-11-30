# Deep Learning Projects

A collection of deep learning experiments and projects.

## Projects

| Project | Description |
|---|---|
| [`weights-vs-context`](./weights-vs-context) | Does a small LLM answer better from fine-tuned weights, retrieved context (RAG), or both? A controlled 4-condition experiment on Gemma 2B + agricultural Q&A, with LLM-as-judge scoring and a leak-proof train/test/knowledge-base split. |
| [`selective-context-distillation`](./selective-context-distillation) | Can a model's own inconsistency choose which retrieved facts to distill into its weights, without gold labels? Gemma 2B answers with and without a retrieved document, and NLI checks keep only claims that conflict with its no-context answer. On the same agricultural Q&A data, the model declined 43% of documents as off-topic and only 8 of 330 usable pairs showed a real conflict (4 of them genuine errors), too few to train on. |

## Structure

Each project lives in its own subfolder with:
- a notebook (`.ipynb`) containing the full experiment, code, and outputs
- a project-specific `README.md` explaining the question, method, results, and limitations

```
deep-learning-projects/
├── README.md              <- this file
├── weights-vs-context/
│   ├── README.md
│   └── finetune_vs_rag_gemma.ipynb
└── selective-context-distillation/
    ├── README.md
    └── selective_context_distillation_agriculture.ipynb
```
