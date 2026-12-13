# Ministral 3B training target behaviour

D1500 had more refusal targets and a higher overall refusal share. The absolute change among rows recorded as answerable was +138 refusal targets. The behavioural labels combine exact matching for fixed templates with model estimates for the remaining targets.

| Run | Refusal targets among all training rows | Refusal targets among rows recorded answerable |
| --- | ---: | ---: |
| D1000 | 330/751 (43.94%) | 212/584 (36.30%) |
| D1500 | 559/1,221 (45.78%) | 350/930 (37.63%) |
| **D1500 minus D1000** | **+1.84 pp** | **+1.33 pp** |

Both rates count the refusal column only. Partial answers that decline a separate part remain in their own column. The answerable-only denominator uses the recorded source label.

## D1000 training targets

| Recorded answerability | Answer | Refusal | Partial answer and decline | Unclear | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answerable | 370 | 212 | 1 | 1 | 584 |
| Unanswerable | 15 | 118 | 6 | 28 | 167 |
| Missing | 0 | 0 | 0 | 0 | 0 |
| Other | 0 | 0 | 0 | 0 | 0 |
| **Total** | 385 | 330 | 7 | 29 | 751 |

## D1500 training targets

| Recorded answerability | Answer | Refusal | Partial answer and decline | Unclear | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answerable | 575 | 350 | 4 | 1 | 930 |
| Unanswerable | 23 | 209 | 12 | 47 | 291 |
| Missing | 0 | 0 | 0 | 0 | 0 |
| Other | 0 | 0 | 0 | 0 | 0 |
| **Total** | 598 | 559 | 16 | 48 | 1,221 |

## Source lineage

The audit matched 751 rows with the same source ID and identical encoded prompt, assistant supervision mask and answer tokens. It found 0 matched rows with changed target text, 0 matched rows with unchanged targets but different encoding, and 0 unmatched D1000 rows. Exact repeated encoded rows beyond the first copy numbered 0 in D1000 and 0 in D1500. The analysis counted every stored train row.

D1500 added 470 rows with source IDs absent from the original D1000 source pool. Those rows supplied 229/470 (48.72%) refusal targets, including 138/346 (39.88%) among their answerable-labelled rows. The other unmatched D1500 rows comprised 0 with original source IDs and 0 without a source link. Matched rows with changed targets contributed +0 net refusal targets. The added rows account for the full change in refusal counts.

## Verification and interpretation

The audit read the final `bundle/ministral3b-train.jsonl` from completed D1000 archive v445 and D1500 archive v26. It checked each archive, the bundle hash and completed-run binding, decoded the contiguous supervised labels using each archived tokenizer and excluded the 83 validation rows per run. The underlying source exports supplied the recorded answerability only after classification. [D1000 training inventory](training_inventory.json) · [D1500 final audit](../d1500_reproduction_20261111/final26_cpu_audit_passed.json)

The exact-template rule reproduced all 28 known D1000 refusals, including 0 recorded as answerable. D1500 had 28 fixed refusals, including 0 recorded as answerable. The attached Qwen2.5-1.5B-Instruct model used the four-choice rubric on 1,162 distinct remaining target texts. The same target text received the same judgement wherever it appeared. The classifier saw only the target text and rubric. It matched 4/6 fictional controls. It overcalled refusal on one control and missed refusal on another. Project-target classification accuracy remains unmeasured. [Rubric](TARGET_BEHAVIOUR_PROMPT.md) · [Private Kaggle job](https://www.kaggle.com/code/scarletthe0116/motor-d1000-d2000-source-mix-audit) · [Aggregate receipt](target_behaviour_receipt.json)

The rise in the refusal share for answerable-labelled training rows is consistent with increased refusal supervision and could help explain the observed over-refusal. The classifier errors warrant caution about the size of the estimated shift. In the paired evaluation, refusals on the 67 answerable questions rose from 54 to 66 for closed-book SFT and from 7 to 15 for SFT plus RAG. Establishing causality would require a controlled rerun. [Evaluation comparison](../analysis/D1500_Metrics.csv)
