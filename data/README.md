# Data catalogue

Use this index to find the source, training split and results for each release. Dataset names are milestones. They do not state the training population.

| Release | Population and split | Evidence |
| --- | --- | --- |
| Initial motor comparison | 21 fine-tuning examples. Select the 76 motor questions separately from the 140 mixed-insurance items. | [Initial matrix](../experiments/2026-10-20/results/model_summary.csv) |
| D1000 | 1,000 source rows including 462 independently verified. 751 training, 83 validation. The 912 outputs across three models and four conditions have 833 valid semantic grades at checkpoint 444. | [D1000 v1](https://www.kaggle.com/datasets/scarletthe0116/uk-motor-qa-d1000-training/versions/1), [public results](../reports/d1000_final/), [archive v445](https://www.kaggle.com/datasets/scarletthe0116/uk-motor-d1000-models-results/versions/445) |
| D1500 | 1,221 training rows, 83 validation rows. The 470 additional training rows retained the original validation set. | [Reviewed training bundle v26](https://www.kaggle.com/datasets/scarletthe0116/uk-motor-d1500-reproduction-20261110-r1/versions/26), [historical comparison](../reports/analysis/D1500_Metrics.csv), [refusal audit](../reports/analysis/historical_training_target_audit.csv) |
| D2000 | 1,000 original and 988 Hastings Direct additions. 1,633 training, 182 validation and 173 excluded. | [Source v4](https://www.kaggle.com/datasets/scarletthe0116/uk-motor-qa-d2000-training/versions/4), [export](https://www.kaggle.com/code/scarletthe0116/d2000-v4-ministral3b-export/output), [topic data](../reports/d1000_d2000_distribution_audit/topic_distribution_closed_choice.csv), [adapter checkpoint 410](https://www.kaggle.com/code/scarletthe0116/d2000-v4-ministral3b-part-04/output) |
| Frozen evaluation | 76 unique question IDs per condition. 67 answerable and nine unanswerable. The primary endpoint counts fully correct and supported responses among 67. | [Schema](gold/SCHEMA.md), [frozen v1](https://www.kaggle.com/datasets/scarletthe0116/uk-motor-frozen-evaluation-v2/versions/1), [matched comparison](../reports/analysis/matched_temperature_0.5.csv), [paired results](../reports/d2000_ministral3b_evaluation/) |

## Data lineage and access

1. The [production project](https://github.com/Peanut-butter116/uk-insurance-QA-data) covers source generation. The [D2000 generation workers](../cloud/d2000/) and [training export](../cloud/d2000_training/prepare.py) are separate steps. Inspect historical jobs before use. Some write private checkpoints or call external services.
2. Match source manifest hashes and unique `example_id` values. Keep normalised question groups together. Check for overlap with held-out supporting pages and question text using the [leakage audit](../cloud/d2000_training/leakage.py). The private export receipt contains the exclusion breakdown.
3. Join tasks, contexts, saved outputs and grading records by `qid` and condition. A missing grade remains unresolved. Keep original and revised judgements separately. Do not infer a new score from the display labels alone.
4. Use [the execution guide](../REPRODUCE.md) to request read access to the exact private jobs from the project owner. These links do not grant permission. Keep raw wording, private records, indexes, model weights, receipts and credentials outside the public tree.

## Reading the aggregates

[Evidence register](../reports/analysis/TechM_Evidence_Register.csv) contains counts, units and denominators. Earlier correctness results allowed half credit and used differing judged subsets. The final review counts confirmed full credit. The historical D1500 comparison and the matched 0.5 experiment therefore have separate tables. Refusal target rates are detector estimates, not human labels.

[Original hashes](../reports/analysis/Source_Hashes.csv) preserve source identifiers at collection time. In that file, paths at revision 905834d refer to the original demo snapshot. Drop the former `research/` prefix for files migrated here. Private hashes are reference values from code, not proof of a fresh private download. Use the [migration notes](../docs/handover.md) for versions.
