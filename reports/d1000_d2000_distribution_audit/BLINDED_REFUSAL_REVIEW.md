# Blinded refusal-supervision review

**Ready for human review.** Private Kaggle version 11 reproduced the published classification counts and lineage, then saved the shuffled 80-case packet. All cases had policy text verified in the archived training input. Both judgement fields are blank for every case. The local receipt contains aggregates only. [Preparation receipt](blinded_review_preparation_receipt.json)

## Sampling plan

The review uses only training rows recorded as answerable. The 470 D1500 additions form their own group, so the 751 training rows shared with D1000 can only enter through D1000. The fixed random seed is `20261123`. Sampling is without replacement within each stratum, followed by a shuffle of all 80 cases. The classifier strata come from the completed target-behaviour audit. [Previous comparison](TARGET_BEHAVIOUR_REPORT.md)

| Source group | Existing classifier stratum | Eligible rows | Review sample |
| --- | --- | ---: | ---: |
| D1000 | Flagged as full refusal | 212 | 20 |
| D1000 | Other target behaviour | 372 | 20 |
| D1500-only additions | Flagged as full refusal | 138 | 20 |
| D1500-only additions | Other target behaviour | 208 | 20 |
| **Total** | | **930** | **80** |

## Private reviewer workflow

Private Kaggle version 11 contains `blinded_review_view.html` and `blinded_review_entry.py` in its Output tab. The view shows only an opaque case ID, the question, the policy excerpt decoded from the masked training input, and the supervised assistant target. It does not expose the classifier prediction, source group, source ID or selection order within a stratum. Each case has two blank judgement fields. The evidence and targets retain their original wording, so policy wording can still identify an insurer. [Private Kaggle audit](https://www.kaggle.com/code/scarletthe0116/motor-d1000-d2000-source-mix-audit)

Open the HTML in the private Kaggle Output tab. If Kaggle offers file information only, attach the output of that exact version to an owner-only Kaggle notebook and render the mounted file there. Copy the blank entry template into a second code cell in the same private notebook, fill it during review, and run it after all 80 cases are complete. This writes `blinded_review_human.json` to the notebook's private working directory. Save the notebook privately. The opaque IDs in the template match those in the HTML in display order.

```python
from pathlib import Path
from IPython.display import HTML, display

[packet] = Path("/kaggle/input").rglob("blinded_review_view.html")
display(HTML(packet.read_text()))
```

Independently assess the target and supplied evidence. A definite policy exclusion is a substantive answer. For evidence, judge what the question and excerpt establish regardless of what the assistant target says. Use `missing` when no policy evidence was supplied. Use `none` when evidence is present but supplies no substantive answer to the question. Help text and permissible response codes are in the packet.

## Analysis after human review

The analysis reconstructs the deterministic in-memory sample from the same source and classifier pins and checks the original aggregate tables. The reviewer packet carries no group or classifier key. The analysis accepts a completed private judgement file with exactly one behaviour and one evidence decision for each opaque ID. It releases aggregate counts and estimates.

For each classifier-flagged stratum, report the number of human-confirmed full refusals out of 20. For each other stratum, report the number of human-confirmed full refusals the classifier missed out of 20. Report the joint count of human-confirmed full refusals with enough evidence for a full answer. Keep missing evidence visible in the behaviour-by-evidence counts.

Estimate each group rate as the sum of its two stratum rates weighted by their actual eligible row counts. D1000 uses weights 212/584 and 372/584. The additions use 138/346 and 208/346. Report weighted full-refusal rates and weighted rates of refusing despite full evidence. Also report the estimated proportion of full refusals with full evidence. The planned 95% difference bounds use exact finite-population hypergeometric intervals with Bonferroni adjustment across the four strata.

This is a diagnostic review. Before any human judgement, the worst-case normal-approximation half-width for the difference is **21.58 percentage points** after finite-population correction. Even if all flagged sample cases are confirmed and no missed refusals are found, the conservative 95% interval would be **−18.38 to +24.01 percentage points**, including zero. The sample should help identify misclassifications and evidence mismatch. It is poorly suited to resolving a **3.58-point** gap. The actual interval depends on the human judgements.
