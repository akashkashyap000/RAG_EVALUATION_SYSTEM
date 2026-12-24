# RAG Evaluation System

A RAG question-answering agent over a PDF, evaluated with DeepEval.

## Project structure

```
RAG1/                  RAG agent: indexing, retrieval, prompts
versions/v1/           runner, metrics and summary scripts
single_tests/          scripts for testing one metric at a time
pdfs/                  source document
eval_dataset.jsonl     test questions
results1.jsonl         generated answers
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

## Results (7 questions, judge: openai/gpt-oss-20b, threshold 0.7)

| Metric | Average | Passed |
|--------|:-------:|:------:|
| Answer Relevancy | 0.98 | 7/7 |
| Faithfulness | 1.00 | 7/7 |
| Contextual Relevancy | 0.51 | 1/7 |
| Correctness | 1.00 | 7/7 |

Answers were correct and grounded, but retrieval returned extra text. Next step: tune top-k and chunk size.
