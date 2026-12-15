# Research handover

The primary repository started this consolidation at [dc06e84](https://github.com/Peanut-butter116/uk-motor-insurance-dslm/tree/dc06e847e34ae145ab40f6874570481879f49a1b). Its original D1000 report is preserved in [D1000.md](../D1000.md). The D1000 renderer now writes there by default.

## Where the files went

- [Demo handover snapshot](https://github.com/Peanut-butter116/insurance-dslm-demo/tree/316c3e65f25c8b2535bc77dddf82d8b6fd3be473) contained 117 research files. The 52 overlapping files matched byte for byte. The other 65 were incorporated at their original research-root paths. For example, former `research/cloud/d2000_training/` is now [cloud/d2000_training/](../cloud/d2000_training/).
- The original migration preserved all three Office files. On 15 December 2026, the author supplied PDF editions of the [white paper](../deliverables/TechM_White_Paper.pdf) and [internship report](../deliverables/TechM_Internship_Report.pdf) to replace the Word copies. The presentation is unchanged. Older links embedded in these documents can refer to the demo repository. For historical paths use the snapshot above. The [current index](../README.md#find-the-evidence) points to the research files here.
- [Optional rescore source](https://github.com/Peanut-butter116/insurance-dslm-demo/commit/cf7f0e22803f8a05ff7bdd4ad7d80f1d96360977) adds an opt-in normalisation flag, a read-only job and a regression test. Original scoring remains the default.
- The website retains the deployed HTML, examples, replay, manual, interface code, deployment utilities and web tests. The private batch tool lives in [scripts/](../scripts/handover_batch.py). Pass `--research-root .` from this checkout.
- The D1500 and D2000 project chart packs supplied [the historical comparison and refusal tables](../reports/analysis/). The original project files and their hashes are recorded separately. The project evidence register uses historical source names. No private case records were added.

## Local reproduction

Run the [quick check](../README.md#clean-checkout-walkthrough). To regenerate the six white paper plots from the checked-in aggregates, run the following from the repository root in your virtual environment.

```sh
python -m pip install matplotlib numpy
python scripts/plot_white_paper.py
```

Outputs go to `reports/analysis/figures/`. The [data catalogue](../data/README.md) distinguishes public results from private assets. The reviewed configuration used 1,633 training rows, checkpoint 410 and frozen contexts. The model judge and the optional Qwen decision checker had different roles. TypeSafe Jev was considered but never used.

## Final evidence and remaining gaps

The [final repository audit](consolidation_audit_2026-12-13.md) records recovered sources and verified aggregates. It identifies the public HTML release commit and the associated private exporter. The original public renderer remains unavailable.

The [data catalogue](../data/README.md#split-reconciliation-and-checksums) reconciles the completed splits and links the saved checksums. For scorers and experimental findings, see the [paired punctuation sensitivity check](../reports/d2000_ministral3b_evaluation/refusal_scoring_sensitivity.md) and the [private blinded evidence review](https://www.kaggle.com/code/scarletthe0116/d2000-shared-temperature-correctness/output). The nine-case review queue still requires a policy specialist.
