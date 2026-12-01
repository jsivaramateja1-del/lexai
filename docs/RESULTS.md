# Measured results

One place for every number the project claims, so the README, the report and the slides cannot
disagree. Re-run the commands in the right-hand column before quoting a figure.

**Last measured:** 1 December 2026, on the shipped configuration (629 chunks, threshold 0.40).

## Retrieval and answering

| Metric | Value | Command |
| --- | --- | --- |
| Corpus | 2 statutes, 120 pages, 629 chunks | `python -m scripts.ingest --reset` |
| Retrieval hit@5 | **79.4%** (27 of 34 answerable questions) | `python -m scripts.run_eval` |
| Top-1 correct | **44.1%** (15 of 34) | same |
| Citations present | **100%** of answered questions | same |
| Median retrieval latency | ~1.0 s (local embeddings + keyword index) | same |
| Mean agent attempts | 1.8 per question, capped at 4 | same |
| Refusal on off-topic questions | 3 of 5 | same |
| Unit tests | 66 | `python -m pytest tests -q` |
| System checks | 41 | `python tests/selfdrive.py` |

## Reading these honestly

- **hit@5 is the number that matters most.** If an expected page is among the five retrieved
  passages, the model can cite it; if it is not, no model quality recovers the answer.
- **top-1 understates ranking skill.** Several questions have three acceptable pages, so being
  second is not a failure — it is a different valid page.
- **Refusal is 3 of 5, not 5 of 5.** Two off-topic questions still receive an answer. Refusal is a
  threshold, not a proof; both misses are named in `eval/results.csv`.
- **Latency is measured without the model** in quote mode. With the Sarvam call the end-to-end time
  is roughly 2.5 s per question.

## Threshold choice

The refusal threshold was chosen by sweeping it across the evaluation set rather than guessing.

| Threshold | hit@5 | Answered | Off-topic refused | False answers |
| --- | --- | --- | --- | --- |
| 0.35 | 79.4% | 23/34 | 3/5 | 2 |
| 0.40 | 79.4% | 25/34 | 3/5 | 2 |
| 0.45 | 79.4% | 27/34 | 2/5 | 3 |
| 0.50 | 79.4% | 30/34 | 2/5 | 3 |

**0.40 is shipped.** It answers two more questions than 0.35 without adding a false answer, and it
is the last setting before precision starts to fall. Lowering further buys recall with invented
answers, which is the wrong trade for a legal assistant.

## What was not measured

- **Faithfulness.** Citation presence is measured; whether every claim is supported by the passage
  it cites is not. That is the next evaluation to build.
- **Indian-language queries.** The embedding model is multilingual, but no Indian-language question
  is in the set, so no claim is made about that path.
- **Concurrency and load.** ChromaDB runs in local single-process mode; two users at once are fine,
  a crowd is not.
