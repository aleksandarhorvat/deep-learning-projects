# Deep Learning Projects

A collection of deep learning experiments and projects — model fine-tuning,
evaluation methodology, and applied NLP/RAG work, each documented as a
standalone, reproducible notebook in its own subfolder.

## Projects

| Project | Description |
|---|---|
| [`weights-vs-context`](./weights-vs-context) | Does a small LLM answer better from fine-tuned weights, retrieved context (RAG), or both? A controlled 4-condition experiment on Gemma 2B + agricultural Q&A, with LLM-as-judge scoring and a leak-proof train/test/knowledge-base split. |

## Structure

Each project lives in its own subfolder with:
- a notebook (`.ipynb`) containing the full experiment, code, and outputs
- a project-specific `README.md` explaining the question, method, results, and limitations

```
deep-learning-projects/
├── README.md              <- this file
└── weights-vs-context/
    ├── README.md
    └── finetune_vs_rag_gemma.ipynb
```

## Adding a new project

1. Create a new subfolder named with the `word-word-word` convention (e.g. `weights-vs-context`).
2. Add the notebook and a project-level `README.md`.
3. Add a row to the table above.
