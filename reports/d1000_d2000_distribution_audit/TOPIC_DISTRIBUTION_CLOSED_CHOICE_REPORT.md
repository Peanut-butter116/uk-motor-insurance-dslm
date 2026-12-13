# D1000–D2000 question topics

**Classification coverage:** D1000 1,000/1,000 (100.00%), Hastings Direct additions 988/988 (100.00%), and D2000 overall 1,988/1,988 (100.00%). These are **LLM-assigned topic estimates**. Technical failures totalled 0, with 0 input failures and 0 inference failures.

The private rerun scored all 1,988 records in source v1 and v4, including the 255 that had a valid label in the prior run. The 1,000 unchanged records contribute one judgment each to both summaries. For every row, D1000 plus the additions equals D2000 overall.

| Category | D1000 n | D1000 % | Hastings Direct additions n | Hastings Direct additions % | D2000 overall n | D2000 overall % | Additions minus D1000 (percentage points) | D2000 overall minus D1000 (percentage points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| own_vehicle_damage_repair | 122 | 12.20% | 115 | 11.64% | 237 | 11.92% | -0.56 | -0.28 |
| fire_theft_security | 95 | 9.50% | 98 | 9.92% | 193 | 9.71% | +0.42 | +0.21 |
| glass_windscreen | 10 | 1.00% | 21 | 2.13% | 31 | 1.56% | +1.13 | +0.56 |
| third_party_liability_legal | 89 | 8.90% | 48 | 4.86% | 137 | 6.89% | -4.04 | -2.01 |
| courtesy_replacement_vehicle | 58 | 5.80% | 36 | 3.64% | 94 | 4.73% | -2.16 | -1.07 |
| breakdown_recovery | 57 | 5.70% | 52 | 5.26% | 109 | 5.48% | -0.44 | -0.22 |
| personal_injury_belongings | 27 | 2.70% | 27 | 2.73% | 54 | 2.72% | +0.03 | +0.02 |
| drivers_vehicles_permitted_use | 51 | 5.10% | 67 | 6.78% | 118 | 5.94% | +1.68 | +0.84 |
| driving_abroad | 113 | 11.30% | 140 | 14.17% | 253 | 12.73% | +2.87 | +1.43 |
| claims_policy_administration | 342 | 34.20% | 356 | 36.03% | 698 | 35.11% | +1.83 | +0.91 |
| other_unclear | 36 | 3.60% | 28 | 2.83% | 64 | 3.22% | -0.77 | -0.38 |
| classification_failed | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% | +0.00 | +0.00 |

## Largest topic differences

The most common named topics overall were claims and policy administration at 698/1,988 (35.11%), driving abroad at 253/1,988 (12.73%), own vehicle damage and repair at 237/1,988 (11.92%).

**Increases**

- **Driving abroad** had 113/1,000 (11.30%) in D1000, 140/988 (14.17%) in the additions and 253/1,988 (12.73%) overall. The shifts were +2.87 points for additions and +1.43 points overall.
- **Claims and policy administration** had 342/1,000 (34.20%) in D1000, 356/988 (36.03%) in the additions and 698/1,988 (35.11%) overall. The shifts were +1.83 points for additions and +0.91 points overall.
- **Drivers, vehicles and permitted use** had 51/1,000 (5.10%) in D1000, 67/988 (6.78%) in the additions and 118/1,988 (5.94%) overall. The shifts were +1.68 points for additions and +0.84 points overall.

**Decreases**

- **Third-party liability and legal** had 89/1,000 (8.90%) in D1000, 48/988 (4.86%) in the additions and 137/1,988 (6.89%) overall. The shifts were -4.04 points for additions and -2.01 points overall.
- **Courtesy or replacement vehicle** had 58/1,000 (5.80%) in D1000, 36/988 (3.64%) in the additions and 94/1,988 (4.73%) overall. The shifts were -2.16 points for additions and -1.07 points overall.
- **Other or unclear** had 36/1,000 (3.60%) in D1000, 28/988 (2.83%) in the additions and 64/1,988 (3.22%) overall. The shifts were -0.77 points for additions and -0.38 points overall.

## Scoring and interpretation

Model `qwen-lm/qwen2.5/transformers/1.5b-instruct/1` used prompt `motor-topic-closed-choice-v2` and float32 inference. The pinned tokenizer verified each A–K candidate as a distinct single token at the assistant answer position with no leading space. The same assistant boundary was verified on 1,988 prompts. The scorer selected the highest next-token logit among those candidates. The prompt contained the question and fixed topic codebook and excluded source metadata. [Code-to-topic mapping and prompt](TOPIC_PROMPT_CLOSED_CHOICE.md)

The prior run allowed 16 new tokens initially and 32 on retry. The longest checked label continuation used 6 tokens. Both caps could accommodate every allowed label. Its parser received only generated tokens. The greedy retry changed the cap but retained the same early rejection of text that did not match any label prefix, so it could not recover a response already rejected for that reason. The prior aggregate receipts did not retain rejected strings or their stop reasons. The cause of its 1,733 failures remains unknown. [Previous aggregate report](TOPIC_DISTRIBUTION_REPORT.md)

Semantic accuracy remains unmeasured because the audit has no independent reference labels. In the earlier fictional test, the same model assigned a courtesy-car question to theft. That case illustrates the risk of assigning an incident label when the customer asks about a benefit. [Earlier smoke receipt](offline_classifier_smoke_receipt.json)

[Aggregate CSV](topic_distribution_closed_choice.csv) · [Grouped chart](topic_distribution_closed_choice.png) · [Aggregate run receipt](topic_closed_choice_receipt.json)
