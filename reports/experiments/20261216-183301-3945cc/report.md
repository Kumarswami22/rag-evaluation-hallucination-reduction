# Experiment 20261216-183301-3945cc

Use hybrid c768/154 k3: objective 0.949 against 0.844 on the test split.

| Setting | Value |
|---|---|
| Baseline | vector c512/51 k5 |
| Candidate (best on dev) | hybrid c768/154 k3 |
| Answer model | not used |
| Judge model | not used |
| Embedding model | fastembed/BAAI/bge-small-en-v1.5 |
| Reranker | Xenova/ms-marco-MiniLM-L-6-v2 |
| Dataset | norvane-qa 1.0 (`4dcd11d81ffe`) |
| Documents | 50 (`7369927b7a12`) |
| Run at | 2026-12-16 18:33 UTC |

## Baseline and candidate on the test split

These questions were not used to choose the candidate. The interval is a 95% paired bootstrap of the change. If it includes zero, the data does not show a difference. Latency is listed but not judged: the runs happened one after the other, so other load on the machine affects them differently.

> Small sample: at most 23 questions per metric. Only large differences can be detected.

| Metric | Source | Baseline | Candidate | Change | 95% interval | n | Result |
|---|---|---|---|---|---|---|---|
| Context precision | labels | 0.838 | 0.971 | +15.8% | +0.040 to +0.244 | 23 | better |
| Context recall | labels | 0.848 | 0.935 | +10.3% | +0.000 to +0.217 | 23 | no clear difference |
| Hit rate | labels | 0.913 | 1.000 | +9.5% | +0.000 to +0.217 | 23 | no clear difference |
| Mean reciprocal rank | labels | 0.848 | 0.978 | +15.4% | +0.043 to +0.239 | 23 | better |
| Document recall | labels | 0.935 | 0.935 | +0.0% | +0.000 to +0.000 | 23 | no clear difference |
| Context size (tokens, approx.) | labels | 2,943 | 2,456 | -16.5% | -598 to -375 | 23 | better |
| Retrieval latency (ms) | measured | 98.8 | 58.5 | -40.7% | -62.3 to -20.8 | 23 | not judged |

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

## What the candidate changes

| Parameter | Baseline | Candidate |
|---|---|---|
| `chunk_size` | 512 | 768 |
| `chunk_overlap` | 51 | 154 |
| `top_k` | 5 | 3 |
| `mode` | vector | hybrid |

The comparison covers all of these changes together. Use the sweep to see the effect of one parameter while the others stay fixed.
