# Refusal scoring sensitivity to typographic apostrophes

The [archived paired CSV](paired_temperature_comparison.csv) uses the original exact-phrase refusal detector. A typographic apostrophe prevented that detector from recognising a policy-handler escalation. The opt-in rescore maps U+2018 and U+2019 to the ASCII apostrophe **only for refusal detection**. The original responses and citation input text are preserved.

On 13 December 2026, a [private CPU job, version 3](https://www.kaggle.com/code/scarletthe0116/d2000-paired-apostrophe-audit-20261213/output) ran with internet disabled and the original 0.5 and 0.8 Kaggle outputs mounted read-only. It reproduced the historical counts for both temperatures and checked the saved prediction digest, frozen input digests, matching question IDs, base model, adapter, seed and prompt evidence before applying the sensitivity rule. The [aggregate receipt](refusal_sensitivity_aggregate.json) is the only result copied into the public tree.

| Measure | 0.5 historical | 0.5 normalised | 0.8 historical | 0.8 normalised |
| --- | ---: | ---: | ---: | ---: |
| False refusals | 7/67 | 7/67 | 2/67 | 2/67 |
| Correct refusals | 6/9 | 7/9 | 5/9 | 6/9 |
| Parsed under the temperature scorer's rule | 70/76 | 71/76 | 66/76 | 67/76 |
| Citations resolved | 85/91 | 85/91 | 93/94 | 93/94 |

Each run moved one unanswerable response from answer to refusal. After normalisation, on answerable questions 60 were answered at both temperatures, five changed from refusal to answer at 0.8 and two were refused at both. On unanswerable questions, two were answered at both, one changed from refusal to answer at 0.8 and six were refused at both. The historical unanswerable transitions were three, one and five respectively. The paired difference remains five fewer false refusals at 0.8, one fewer correct refusal and four fewer parsed responses. Citation resolution and its denominators are unchanged.

This is a sensitivity result alongside the historical experiment. It does not regrade correctness or semantic evidence support. The public replay, report, presentation and Qwen analysis retain their archived labels and candidate definitions.

## Recompute in an authorised environment

Mount the original [matched 0.5 outputs](https://www.kaggle.com/code/scarletthe0116/d2000-matched-temperature-evaluation/output) and [paired 0.8 outputs](https://www.kaggle.com/code/scarletthe0116/d2000-paired-temperature-sft-rag/output). Keep the baseline receipt adjacent to its `matched_eval/` tree and the paired receipt next to `temperature_private_predictions.jsonl`. From this repository root in the authorised environment:

```sh
python -m cloud.d2000_evaluation.rescore_temperature \
  /private/baseline/d2000_matched_inference_receipt.json \
  /private/paired/temperature_run_receipt.json > /private/temperature_apostrophe_sensitivity.json
```

The CLI output includes changed question IDs for private verification. To publish a result, use only counts and provenance, as in the aggregate above. No GPU or provider credentials are required for rescoring.
