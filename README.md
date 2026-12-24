# RAG Evaluation System

A Retrieval-Augmented Generation (RAG) agent that answers questions from a PDF, with an evaluation pipeline built on DeepEval.

## Tech stack

Python, LangChain, Groq, DeepEval

## How it works

1. The PDF is split into chunks and indexed.
2. The agent retrieves relevant chunks for each question.
3. A Groq LLM (`openai/gpt-oss-120b`) writes the answer.
4. DeepEval scores the answers using a second model (`openai/gpt-oss-20b`).

## Project structure

```
RAG1/                     RAG agent: indexing, retrieval, prompts
versions/v1/              runner, metrics and summary scripts
single_tests/             scripts for testing one metric at a time
pdfs/                     source document
eval_dataset.jsonl        test questions
results1.jsonl            generated answers
evaluated_results1.jsonl  metric scores
```

## Setup

```bash
uv sync
```

Create a `.env` file:

```
GROQ_API_KEY=your_key
```

## Run (from project root)

```bash
uv run python -m versions.v1.eval_runner1
uv run python -m versions.v1.eval_all_metrics1_fast
uv run python -m versions.v1.evaluation_summary
```

## Results

7 questions, pass threshold 0.7

| Metric | Average | Passed |
|--------|:-------:|:------:|
| Answer Relevancy | 0.98 | 7/7 |
| Faithfulness | 1.00 | 7/7 |
| Contextual Relevancy | 0.51 | 1/7 |
| Correctness | 1.00 | 7/7 |

Answers were correct and grounded, but retrieval returned extra text.

One faithfulness score was missing from the first run and was scored separately with `versions/v1/fix_missing.py`.

## Limitations and next steps

- Small document and small test set with direct questions.
- Tune top-k and chunk size to improve contextual relevancy.
- Add questions whose answers are not in the document.
