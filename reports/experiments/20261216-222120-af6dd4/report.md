# Experiment 20261216-222120-af6dd4

Keep the baseline. hybrid c768/154 k3 broke a guardrail: ragas.answer_relevancy fell from 0.532 to 0.431 (limit 0.05); answer.abstention_correct fell from 0.667 to 0.583 (limit 0.05)

| Setting | Value |
|---|---|
| Baseline | vector c512/51 k5 |
| Candidate (best on dev) | hybrid c768/154 k3 |
| Answer model | ollama/qwen2.5:3b |
| Judge model | ollama/qwen2.5:3b |
| Embedding model | fastembed/BAAI/bge-small-en-v1.5 |
| Reranker | Xenova/ms-marco-MiniLM-L-6-v2 |
| Dataset | norvane-qa 1.0 (`4dcd11d81ffe`) |
| Documents | 50 (`7369927b7a12`) |
| Run at | 2026-12-16 22:21 UTC |

> The answer model also acted as judge. Models tend to rate their own answers favourably, so treat the model-based scores as relative, not absolute.

## Baseline and candidate on the test split

These questions were not used to choose the candidate. The interval is a 95% paired bootstrap of the change. If it includes zero, the data does not show a difference. Latency is listed but not judged: the runs happened one after the other, so other load on the machine affects them differently.

> Small sample: at most 12 questions per metric. Only large differences can be detected.

| Metric | Source | Baseline | Candidate | Change | 95% interval | n | Result |
|---|---|---|---|---|---|---|---|
| Context precision | labels | 0.800 | 0.933 | +16.7% | +0.000 to +0.267 | 10 | no clear difference |
| Context recall | labels | 0.850 | 0.950 | +11.8% | +0.000 to +0.300 | 10 | no clear difference |
| Hit rate | labels | 0.900 | 1.000 | +11.1% | +0.000 to +0.300 | 10 | no clear difference |
| Mean reciprocal rank | labels | 0.800 | 0.950 | +18.7% | +0.000 to +0.300 | 10 | no clear difference |
| Document recall | labels | 0.950 | 0.950 | +0.0% | +0.000 to +0.000 | 10 | no clear difference |
| Context size (tokens, approx.) | labels | 2,778 | 2,422 | -12.8% | -596 to -53.8 | 12 | better |
| Key facts stated | labels and rules | 0.500 | 0.500 | +0.0% | +0.000 to +0.000 | 10 | no clear difference |
| Correct decision to answer or decline | labels and rules | 0.667 | 0.583 | -12.5% | -0.250 to +0.000 | 12 | no clear difference |
| Citation validity | labels and rules | 0.933 | 0.933 | +0.0% | +0.000 to +0.000 | 5 | no clear difference |
| Claim support (deterministic) | labels and rules | 0.933 | 0.933 | +0.0% | +0.000 to +0.000 | 5 | no clear difference |
| Claim faithfulness (combined) | rules + model | 0.933 | 0.933 | +0.0% | +0.000 to +0.000 | 5 | no clear difference |
| Answers with an unsupported claim | rules + model | 0.167 | 0.083 | -50.0% | -0.250 to +0.000 | 12 | no clear difference |
| RAGAS faithfulness | model | 1.000 | 1.000 | +0.0% | +0.000 to +0.000 | 5 | no clear difference |
| RAGAS answer relevancy | model | 0.532 | 0.431 | -19.0% | -0.300 to +0.000 | 10 | no clear difference |
| Judge: mean score | model | 0.700 | 0.750 | +7.1% | -0.067 to +0.167 | 12 | no clear difference |
| Judge: major or critical hallucination | model | 0.083 | 0.000 | -100.0% | -0.250 to +0.000 | 12 | no clear difference |
| Retrieval latency (ms) | measured | 163 | 248 | +52.6% | +46.6 to +123 | 12 | not judged |
| Generation latency (ms) | measured | 38,344 | 40,050 | +4.4% | -11,522 to +14,568 | 12 | not judged |
| Tokens per answer | measured | 2,616 | 2,248 | -14.1% | -565 to -111 | 12 | better |

![Baseline and candidate](comparison.png)

## Retrieval sweep

128 configurations, scored against labelled evidence without a language model and ranked on the dev split. The baseline is number 109. All rows are in `sweep.csv`.

### Best configuration of each strategy

| Configuration | Dev score | Dev recall | Dev precision | Test recall | Test precision | Context tokens | Latency (ms) |
|---|---|---|---|---|---|---|---|
| hybrid c768/154 k3 | 0.972 | 0.974 | 0.969 | 0.935 | 0.971 | 2,456 | 51.3 |
| bm25 c768/77 k5 | 0.968 | 0.974 | 0.961 | 0.935 | 1.000 | 4,114 | 0.374 |
| vector c1024/102 k5 | 0.947 | 0.974 | 0.907 | 0.913 | 0.882 | 5,022 | 73.6 |
| hybrid+rerank c768/154 k8 | 0.933 | 0.974 | 0.872 | 0.957 | 0.900 | 6,231 | 22,299 |

### Top ten and baseline

| Configuration | Dev score | Dev recall | Dev precision | Test recall | Test precision | Context tokens | Latency (ms) |
|---|---|---|---|---|---|---|---|
| hybrid c768/154 k3 | 0.972 | 0.974 | 0.969 | 0.935 | 0.971 | 2,456 | 51.3 |
| hybrid c1024/102 k5 | 0.970 | 0.974 | 0.965 | 0.957 | 0.967 | 5,181 | 51.3 |
| hybrid c1024/102 k8 | 0.970 | 0.974 | 0.965 | 0.957 | 0.967 | 8,027 | 51.3 |
| hybrid c1024/102 k10 | 0.970 | 0.974 | 0.965 | 0.957 | 0.967 | 9,798 | 51.3 |
| hybrid c1024/205 k5 | 0.970 | 0.974 | 0.965 | 0.957 | 0.987 | 5,478 | 45.2 |
| hybrid c1024/205 k8 | 0.970 | 0.974 | 0.965 | 0.957 | 0.987 | 8,351 | 45.2 |
| hybrid c1024/205 k10 | 0.970 | 0.974 | 0.965 | 0.957 | 0.987 | 10,287 | 45.2 |
| hybrid c768/154 k8 | 0.970 | 0.974 | 0.964 | 0.935 | 0.971 | 6,256 | 51.3 |
| hybrid c768/154 k10 | 0.970 | 0.974 | 0.964 | 0.957 | 0.954 | 7,948 | 51.3 |
| hybrid c768/154 k5 | 0.969 | 0.974 | 0.963 | 0.935 | 0.971 | 3,946 | 51.3 |
| vector c512/51 k5 | 0.874 | 0.921 | 0.804 | 0.848 | 0.838 | 2,943 | 53.0 |

![Retrieval sweep](retrieval_sweep.png)

Lines that coincide hide each other: where a strategy seems to be missing, it has the same value as a visible one.

## Why answers failed

Each question is assigned the earliest pipeline stage that failed.

| Diagnosis | Baseline | Candidate |
|---|---|---|
| false abstention | 3 | 4 |
| hallucination | 1 | 1 |
| ok | 6 | 6 |
| poor ranking | 2 | 1 |

### Unsupported or contradicted claims

| Run | Question | Claim | Verdict |
|---|---|---|---|
| Baseline | multi_document-02 | The change in revenue from the third to the fourth quarter of 2023 was an increase of 5.4 million euros. | unsupported |
| Baseline | multi_document-04 | Yusra Haddad is the site manager at the site where the VB-610 is assembled. | unsupported |
| Baseline | multi_document-04 | Yusra Haddad is mentioned in the documentation. | unsupported |
| Candidate | multi_document-02 | The change in revenue from the third to the fourth quarter of 2023 was an increase of 5.4 million euros. | unsupported |

## Latency and cost

| Run | Retrieval median (ms) | Retrieval p95 | Generation median (ms) | Generation p95 | Tokens per answer | Cost per answer (USD) |
|---|---|---|---|---|---|---|
| Baseline | 181 | 295 | 46,794 | 66,979 | 2,616 | n/a |
| Candidate | 315 | 378 | 39,888 | 58,695 | 2,248 | n/a |

## What the candidate changes

| Parameter | Baseline | Candidate |
|---|---|---|
| `chunk_size` | 512 | 768 |
| `chunk_overlap` | 51 | 154 |
| `top_k` | 5 | 3 |
| `mode` | vector | hybrid |

The comparison covers all of these changes together. Use the sweep to see the effect of one parameter while the others stay fixed.
