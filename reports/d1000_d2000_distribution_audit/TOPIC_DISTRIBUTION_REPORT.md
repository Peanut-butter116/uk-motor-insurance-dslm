# D1000–D2000 question-topic distribution

These are **LLM-assigned topic estimates** for D1000 source v1 and D2000 source v4. The private run verified 1,000 unchanged D1000 records and 988 Hastings Direct additions. It classified each of the 1,988 source records once, with one retry for an invalid output, and reused each shared judgment in both summaries. Counts reconcile for every category.

**Label coverage:** 255/1,988 records produced valid labels (12.83%). The remaining 1,733 (87.17%) produced invalid outputs after the retry. With this coverage, the named-topic counts and changes describe the labels returned by this run. They provide insufficient evidence for a reliable comparison of the underlying topic mix.

| Category | D1000 n | D1000 % | D2000-only n | D2000-only % | D2000 overall n | D2000 overall % | Change from D1000 to D2000 (percentage points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| own_vehicle_damage_repair | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% | +0.00 |
| fire_theft_security | 5 | 0.50% | 5 | 0.51% | 10 | 0.50% | +0.00 |
| glass_windscreen | 1 | 0.10% | 4 | 0.40% | 5 | 0.25% | +0.15 |
| third_party_liability_legal | 1 | 0.10% | 0 | 0.00% | 1 | 0.05% | -0.05 |
| courtesy_replacement_vehicle | 4 | 0.40% | 10 | 1.01% | 14 | 0.70% | +0.30 |
| breakdown_recovery | 17 | 1.70% | 14 | 1.42% | 31 | 1.56% | -0.14 |
| personal_injury_belongings | 2 | 0.20% | 5 | 0.51% | 7 | 0.35% | +0.15 |
| drivers_vehicles_permitted_use | 35 | 3.50% | 45 | 4.55% | 80 | 4.02% | +0.52 |
| driving_abroad | 8 | 0.80% | 14 | 1.42% | 22 | 1.11% | +0.31 |
| claims_policy_administration | 36 | 3.60% | 29 | 2.94% | 65 | 3.27% | -0.33 |
| other_unclear | 15 | 1.50% | 5 | 0.51% | 20 | 1.01% | -0.49 |
| classification_failed | 876 | 87.60% | 857 | 86.74% | 1733 | 87.17% | -0.43 |

## Main findings

- The most common named topics overall were `drivers_vehicles_permitted_use` 80 (4.02%), `claims_policy_administration` 65 (3.27%), `breakdown_recovery` 31 (1.56%).

- The largest topic-share increases were `drivers_vehicles_permitted_use` 35 (3.50%) in D1000 and 80 (4.02%) overall (+0.52 pp), `driving_abroad` 8 (0.80%) in D1000 and 22 (1.11%) overall (+0.31 pp), `courtesy_replacement_vehicle` 4 (0.40%) in D1000 and 14 (0.70%) overall (+0.30 pp).

- The largest topic-share decreases were `other_unclear` 15 (1.50%) in D1000 and 20 (1.01%) overall (-0.49 pp), `claims_policy_administration` 36 (3.60%) in D1000 and 65 (3.27%) overall (-0.33 pp), `breakdown_recovery` 17 (1.70%) in D1000 and 31 (1.56%) overall (-0.14 pp).

- The Hastings Direct additions contributed most heavily to `drivers_vehicles_permitted_use` 45 (4.55%), `claims_policy_administration` 29 (2.94%), `breakdown_recovery` 14 (1.42%), `driving_abroad` 14 (1.42%).

## Model and validation

Model `qwen-lm/qwen2.5/transformers/1.5b-instruct/1` used [`motor-topic-v1`](TOPIC_PROMPT.md). Decoding used float32, deterministic greedy generation, batches of up to 24, and caps of 16 tokens initially and 32 on retry. It stopped on an exact label, invalid label prefix, end token or token cap. The judge received only the codebook prompt and question text.

The run retried 876 D1000 and 857 D2000-only outputs. The overall totals include `classification_failed` 1,733 (87.17%) and `other_unclear` 20 (1.01%). The percentages include these records in their original denominators. An earlier smoke test with the same model and a different prompt assigned a courtesy-car question to theft. That observed error is a limitation of interpreting the estimates. [Earlier smoke receipt](offline_classifier_smoke_receipt.json)

[Private Kaggle job](https://www.kaggle.com/code/scarletthe0116/motor-d1000-d2000-source-mix-audit) · [Aggregate CSV](topic_distribution.csv) · [Grouped chart](topic_distribution.png)
