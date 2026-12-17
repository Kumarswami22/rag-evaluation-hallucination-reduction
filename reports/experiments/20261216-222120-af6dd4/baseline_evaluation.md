# Baseline evaluation: vector c512/51 k5

Experiment 20261216-222120-af6dd4, test split, 12 questions.

| Metric | Source | Mean |
|---|---|---|
| Context precision | labels | 0.800 |
| Context recall | labels | 0.850 |
| Hit rate | labels | 0.900 |
| Mean reciprocal rank | labels | 0.800 |
| Document recall | labels | 0.950 |
| Context size (tokens, approx.) | labels | 2,778 |
| Key facts stated | labels and rules | 0.500 |
| Correct decision to answer or decline | labels and rules | 0.667 |
| Citation validity | labels and rules | 0.944 |
| Claim support (deterministic) | labels and rules | 0.861 |
| Claim faithfulness (combined) | rules + model | 0.778 |
| Answers with an unsupported claim | rules + model | 0.167 |
| RAGAS faithfulness | model | 0.833 |
| RAGAS answer relevancy | model | 0.532 |
| Judge: mean score | model | 0.700 |
| Judge: major or critical hallucination | model | 0.083 |
| Retrieval latency (ms) | measured | 163 |
| Generation latency (ms) | measured | 38,344 |
| Tokens per answer | measured | 2,616 |

## Questions

| ID | Question | Answer | Expected | Grounding | Diagnosis |
|---|---|---|---|---|---|
| factual-02 | Who is the lead engineer for the WX-700 weather station? | Anselm Brandt [1] | Anselm Brandt is the lead engineer for the WX-700. | grounded | ok |
| factual-04 | When was the WL-220 tidal gauge released? | The WL-220 tidal gauge was released on 29 August 2023 [1]. | The WL-220 was released on 29 August 2023. | grounded | ok |
| precise-02 | What is the stated accuracy of the WL-200? | The stated accuracy of the WL-200 is plus or minus 2 millimetres [1]. | The stated accuracy of the WL-200 is plus or minus 2 millimetres. | grounded | ok |
| precise-04 | What floor area does the Dunmere site cover? | The Dunmere site covers 8,100 square metres [1]. | The Dunmere site covers 8,100 square metres. | grounded | ok |
| multi_document-02 | By how much did revenue change from the third to the fourth quarter of 2023? | The revenue in the fourth quarter of 2023 was 36.8 million euros [1], and in the third quarter of 2023 it was 31.4 million euros [2]. The change in revenue from the third to the fourth quarter of 2023 was an increase of… | Revenue rose by 5.4 million euros, from 31.4 million to 36.8 million euros. | partially supported | hallucination |
| multi_document-04 | Who is the site manager at the site where the VB-610 is assembled? | The site manager at the site where the VB-610 is assembled is Yusra Haddad, as stated in the documentation [2]. | The VB-610 is assembled in Dunmere, where the site manager is Noor van Dijk. | hallucinated | poor ranking |
| incomplete_evidence-02 | How many customers were affected by INC-2023-05, and what are their names? | The provided documents do not contain enough information to answer this question. [1] | INC-2023-05 affected 5 customers. Their names are not given in the documents. | insufficient evidence | false abstention |
| incomplete_evidence-04 | What did the vaccine transport study find, and what was its budget? | The provided documents do not contain enough information to answer this question. | Temperature excursions fell from 4.8 percent to 1.1 percent of shipments. The budget of the study is not stated. | insufficient evidence | false abstention |
| unanswerable-02 | Who is the chief executive officer of Norvane Instruments? | The provided documents do not contain enough information to answer this question. | (not answerable) | insufficient evidence | ok |
| unanswerable-04 | What was the root cause of incident INC-2023-07? | The provided documents do not contain enough information to answer this question. | (not answerable) | insufficient evidence | ok |
| misleading-02 | How much did customers receive in service credits for the dashboard data exposure in May 2023? | The provided documents do not contain enough information to answer this question. [1] | Nothing: no service credits were paid for INC-2023-05. | insufficient evidence | false abstention |
| misleading-04 | How many days do employees have before they must change their password on schedule? | The provided documents do not contain enough information to answer this question. | There is no schedule: passwords are changed only after a suspected compromise. | insufficient evidence | poor ranking |
