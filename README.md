# UK motor insurance policy-grounded question answering

**[Open the live demo](https://peanut-butter116.github.io/insurance-dslm-demo)**

**Main research repository** | Sijia He | Tech Mahindra Makers Lab, London

This Tech Mahindra Makers Lab project studies whether a small language model can answer UK motor insurance questions from retrieved policy wording and refuse when the wording is insufficient. At each temperature, the automated review confirmed **37 fully correct and supported answers out of 67 answerable questions (55.2%)**. Only 32 questions met both criteria at both temperatures. At the selected setting of 0.5, the model also declined six of nine unanswerable questions.

## Final deliverables

Sijia He prepared these three documents for the Tech Mahindra Makers Lab internship. Open either PDF to read it on GitHub. For the presentation, select **Download raw file** and open it in PowerPoint to use Presenter View.

| File | When to use it |
| --- | --- |
| [TechM_Presentation.pptx](deliverables/TechM_Presentation.pptx) | Start here for the project overview. The 15 main slides cover the use case, training, evaluation, demo and recommendations. Use Presenter View for the embedded notes and the four appendix slides for detailed comparisons. |
| [TechM_White_Paper.pdf](deliverables/TechM_White_Paper.pdf) | Read Sections 1–4 for the research question, related work, datasets and methods. Sections 5–9 compare models, training sets, retrieval, temperature and the Qwen checker. Section 10 discusses limitations and conclusions. Appendix A explains how to reconstruct the measures. |
| [TechM_Internship_Report.pdf](deliverables/TechM_Internship_Report.pdf) | Read this one-page reflection for Sijia’s contributions, what she learnt from the experiments and acknowledgements to her mentors and the Makers Lab team. |

## Start here

| What you want to do | Start with |
| --- | --- |
| Review consolidation and provenance | [Final repository audit](docs/consolidation_audit_2026-12-13.md) |
| Understand the project | [Final documents](#final-deliverables), then the [experiment index](#reproduce-an-experiment) |
| Trace the figures | [Evidence by finding](#find-the-evidence), [White paper plots](reports/analysis/figures/), [130-row results register](reports/analysis/TechM_Evidence_Register.csv) and [data catalogue](data/README.md) |
| Check the training data | [Source history](docs/dataset_sources.md), [frozen question schema](data/gold/SCHEMA.md), [training split and private assets](REPRODUCE.md) |
| Run a local check | [Two fictional records](#clean-checkout-walkthrough) or the [private batch guide](#run-a-larger-private-dataset) |
| Review weekly presentations | [Weekly slides and meeting PDF](slides/README.md) |
| Review earlier experiments | [October baseline](experiments/2026-10-20/README.md), [D1000 report](D1000.md), [D1500 results](reports/analysis/D1500_Metrics.csv), [D2000 review](reports/d2000_ministral3b_evaluation/) |
| Try the website | [Saved examples](https://peanut-butter116.github.io/insurance-dslm-demo/), [76-question viewer](https://peanut-butter116.github.io/insurance-dslm-demo/test-set.html), [user manual](https://peanut-butter116.github.io/insurance-dslm-demo/handover.html) |

## How to interpret the results

The evaluated demo configuration used D2000 Ministral-3B with supervised fine-tuning and retrieval, temperature 0.5 and the optional Qwen checker disabled. GitHub Pages replays saved material. New questions require the private runtime.

| Automated assessment | 0.5 | 0.8 |
| --- | ---: | ---: |
| Fully correct among the 60 attempted at both settings | 39/60 | 39/60 |
| Fully correct among all answerable questions | 39/67 | 42/67 |
| Fully correct and fully supported | 37/67 | 37/67 |
| False refusals on answerable questions | 7/67 | 2/67 |
| Correct refusals on unanswerable questions | 6/9 | 5/9 |

At 0.8, five additional questions received answers. Two were fully correct with full support, one was correct with partial support and two were incorrect. On the shared questions, the joint count fell from 37 to 35. The two additional supported answers brought it back to 37. The offline checker blocked one of 18 known problem answers. It passed all 14 factual errors.

These are archived, single-seed results. Eight shared pairs still have unresolved correctness grades. The nine-question review queue and the small unanswerable set limit interpretation.

**Paired sensitivity check (13 December 2026).** The [completed rescore](reports/d2000_ministral3b_evaluation/refusal_scoring_sensitivity.md) reproduced both archived runs before normalising typographic apostrophes for refusal detection. At 0.5, correct refusals rose from 6/9 to 7/9 and parsed responses from 70/76 to 71/76. At 0.8, they rose from 5/9 to 6/9 and from 66/76 to 67/76. False refusals, citation resolution and all between-temperature differences stayed the same. The table above retains the original scoring used in the final documents. The [aggregate receipt](reports/d2000_ministral3b_evaluation/refusal_sensitivity_aggregate.json) records the sensitivity analysis separately. Correctness, policy support and the Qwen post-check were not regraded.

## Repository map

| Location | Contents |
| --- | --- |
| [deliverables/](deliverables/) | Final report, white paper and presentation |
| [slides/](slides/) | Weekly meeting decks, the accuracy summary and notes on historical scoring |
| [data/](data/README.md) and [docs/](docs/) | Dataset versions, access, provenance, schema and historical protocols |
| [cloud/](cloud/) | Hosted data generation, training and evaluation jobs. Start with [REPRODUCE.md](REPRODUCE.md) before staging any notebook. |
| [src/](src/), [configs/](configs/) and [train/](train/) | Policy ingestion, retrieval, settings and training utilities |
| [experiments/](experiments/), [eval/](eval/) and [research_lab/](research_lab/) | Experiment code, refusal and citation checks, dataset eligibility and review imports |
| [reports/](reports/) | Aggregate data, audit scripts, prompts, figures and result tables |
| [scripts/](scripts/) and [tests/](tests/) | Private batch CLI, analysis tools and automated regression tests |
| [archive/](archive/) | Earlier frozen research records |

The [website repository](https://github.com/Peanut-butter116/insurance-dslm-demo) maintains the web interface, public examples, replay and deployment tooling. Research changes and final documents belong here. The [handover notes](docs/handover.md) explain the migration and the remaining verification work.

## Reproduce an experiment

Run the commands below from the root of this repository unless a row says otherwise. A staging command builds job files locally. The [execution guide](REPRODUCE.md) gives input versions, Kaggle launch instructions, and the distinction between original workers, private inputs and unavailable source.

| Experiment | Python entry point and command | Inputs and compute | Output |
| --- | --- | --- | --- |
| D1000 export and original training | [Export](cloud/d1000/export.py), [stager](cloud/d1000/stage.py), [training worker](cloud/d1000/train_worker.py). `python -m cloud.d1000.stage --output "$RUN_DIR/d1000"` | Private D1000 inputs, frozen evaluation and migration manifests. GPU for training. | Validated export, adapter and historical predictions. |
| D1500 source validation and reviewed training | [Source audit](cloud/d1500_reproduction/audit.py), [tokenisation checks](cloud/d1500_reproduction/tokenisation.py), [release](cloud/d1500_reproduction/release.py), [GPU coordinator](cloud/d1500_reproduction/gpu_coordinator.py). In the private runtime run `python -c 'from cloud.d1500_reproduction.audit import main; main()'` for the read-only source audit. | Private D1500 source v1, historical D1000 archive and frozen split. The completed training job also needs the reviewed release, checkpoint store and GPU. | Source and tokenisation reconciliation, then the historical 1,221-train/83-validation adapter and predictions. |
| D2000 export, training and verification | [Export](cloud/d2000_training/prepare.py), [stager](cloud/d2000_training/stage.py), [trainer](cloud/d2000_training/train.py), [leakage check](cloud/d2000_training/leakage.py), [verification](cloud/d2000_training/verify.py). `python -m cloud.d2000_training.stage "$RUN_DIR/d2000-export"` | D1000 source v1, D2000 source v4, D1000 result archive v445. The completed recipe used a Kaggle T4. | Export manifest, adapter, checkpoint and reload receipts. |
| D1000 to D2000 source topics | [Source inventory](reports/d1000_d2000_distribution_audit/source_inventory.py), [closed-choice scorer](reports/d1000_d2000_distribution_audit/topic_closed_choice.py). In the offline CPU notebook: `python reports/d1000_d2000_distribution_audit/topic_closed_choice.py`. | D1000 v1 and D2000 v4, pinned Qwen weights and offline wheels. | Aggregate [topic distribution](reports/d1000_d2000_distribution_audit/topic_distribution_closed_choice.csv). |
| Policy retrieval and prompt assembly | [Index builder](src/ingest.py), [retrieval and prompts](src/rag.py). `python -m src.ingest` in the authorised research workspace. | Approved policy PDFs, Nomic embedding service and private Chroma directory. BGE reranking for a new batch. | Private chunks and retrieval index. The matched benchmark uses frozen passages. |
| Baseline and matched evaluation | [Historical D1000 evaluation](cloud/d1000/evaluation_only.py), [matched inference](cloud/d2000_evaluation/infer.py), [deterministic scorer](cloud/d2000_evaluation/score.py). `python -m cloud.d2000_evaluation.stage "$RUN_DIR/matched"` | Archived D1000/D2000 adapters, pinned base model, test manifest and original retrieval. GPU inference, CPU deterministic scoring. | Predictions, parse and citation-resolution checks, refusal counts and scoring receipts. |
| Paired D2000 temperature comparison | [Temperature worker](cloud/d2000_evaluation/temperature.py), [stager](cloud/d2000_evaluation/stage_temperature.py). `python -m cloud.d2000_evaluation.stage_temperature "$RUN_DIR/temperature"` | Saved 0.5 output and exact prompts and passages, selected D2000 adapter and private GPU. | 76 new 0.8 predictions and [paired refusal, parsing and citation counts](reports/d2000_ministral3b_evaluation/paired_temperature_comparison.csv). |
| Evidence support and blinded correctness | [Evidence grader](cloud/d2000_evaluation/evidence_grade.py), [blinded second review](cloud/d2000_evaluation/shared_correctness.py), [stager](cloud/d2000_evaluation/stage_shared_correctness.py). `python -m cloud.d2000_evaluation.stage_shared_correctness "$RUN_DIR/review" "$ORIGINAL_GRADE_RECEIPT" "$CATCHUP_RECEIPT"` | Both saved outputs, references, applicable wording, original grades and approved private GPU grader. | Private paired grades, nine-case human-review queue and [aggregate judgments](reports/d2000_ministral3b_evaluation/shared_correctness_aggregate.json). |
| Qwen post-generation check | [Decision worker](cloud/d2000_evaluation/qwen_postcheck.py), [stager](cloud/d2000_evaluation/stage_qwen_postcheck.py). `python -m cloud.d2000_evaluation.stage_qwen_postcheck "$RUN_DIR/qwen" "$TOPIC_NOTEBOOK_PY"` | Exact 0.5 candidates and passages, private anchors, pinned Qwen and offline CPU wheelhouse. | Private binary decisions, joined to the audit afterwards, and [aggregate outcomes](reports/d2000_ministral3b_evaluation/qwen_postcheck_aggregate.json). |
| Test browser, private batch and release | [Private browser](cloud/d2000_evaluation/test_set_browser.py), [batch CLI](scripts/handover_batch.py), [handover checks](scripts/check_handover.py). `python -m cloud.d2000_evaluation.stage_test_set_browser "$RUN_DIR/browser"` or from root `python scripts/check_handover.py`. | Private browser needs the matched outputs and baseline receipt. Public checks and fixture need only the checkout. | Browser with private evidence mapping, batch receipts and aggregate checks. |

See the [source generation and supervision audit commands](REPRODUCE.md#source-generation-and-supervision-audits) for synthetic QA, training targets and the blinded refusal follow-up.

### Clean-checkout walkthrough

Use Python 3.12. From a new checkout, prepare and inspect two fictional records. The fixture exercises the actual prompt builder, refusal detector and citation resolver without model weights or network calls after dependency setup.

```sh
git clone https://github.com/Peanut-butter116/uk-motor-insurance-dslm.git
cd uk-motor-insurance-dslm
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest tests/ -q
python scripts/check_handover.py

RUN_DIR="$(mktemp -d)"
cat > "$RUN_DIR/questions.jsonl" <<'JSONL'
{"id":"sample-01","question":"When does the fictional cover pay for glass repair?","persona":"end_user"}
{"id":"sample-02","question":"Does the fictional policy cover rental motorbikes?"}
JSONL
cat > "$RUN_DIR/contexts.jsonl" <<'JSONL'
{"qid":"sample-01","chunks":[{"id":"sample-glass","text":"Fictional cover pays for glass chip repair after an approved claim.","meta":{"insurer":"Example Mutual","doc_short":"Sample Motor","filename":"sample-motor.pdf","section_id":"G1","section_title":"Glass repair","page":1}}]}
{"qid":"sample-02","chunks":[]}
JSONL
cat > "$RUN_DIR/responses.jsonl" <<'JSONL'
{"qid":"sample-01","answer":"After an approved claim. [Example Mutual, Sample Motor, G1, p.1]","final_answer_present":true}
{"qid":"sample-02","answer":"This isn't addressed in the policy wording I have \u2014 please refer to a policy handler.","final_answer_present":true}
JSONL
python scripts/handover_batch.py --research-root . prepare \
  --questions "$RUN_DIR/questions.jsonl" --contexts "$RUN_DIR/contexts.jsonl" --output "$RUN_DIR/bundle"
python scripts/handover_batch.py --research-root . inspect \
  --bundle "$RUN_DIR/bundle" --responses "$RUN_DIR/responses.jsonl"
```

Expect `Prepared 2 private tasks`, then `responses: 2`, `refusals: 1`, `parsed: 2`, `citations: 1`, and `citations_resolved: 1`. Correctness and semantic support are unscored. Citation resolution means a citation identifies a supplied passage.

### Run a larger private dataset

Use the schemas above with one stable, unique question ID per row and the same ID as `qid` in the contexts file. Supply up to six ordered passages per question, using the illustrated metadata fields. For fresh retrieval use `--index "$PRIVATE_INDEX"` in place of `--contexts`, after building the Chroma index and starting the original embeddings and reranking dependencies. The [execution guide](REPRODUCE.md#new-private-batches) identifies those dependencies and where to obtain the matched runtime receipt, config and adapter. Set the variables below to paths in the private GPU environment, outside the Git checkout.

```sh
python scripts/handover_batch.py --research-root . prepare \
  --questions "$PRIVATE_DIR/questions.jsonl" --contexts "$PRIVATE_DIR/contexts.jsonl" --output "$PRIVATE_DIR/bundle"
python scripts/handover_batch.py --research-root . run \
  --bundle "$PRIVATE_DIR/bundle" --runtime-receipt "$D2000_INFERENCE_RECEIPT" \
  --adapter "$D2000_ADAPTER" --config "$D2000_CONFIG" --output "$PRIVATE_DIR/generated"
python scripts/handover_batch.py --research-root . inspect \
  --bundle "$PRIVATE_DIR/bundle" --responses "$PRIVATE_DIR/generated/predictions/d2000/responses.jsonl"
```

The worker verifies the adapter and effective decoding parameters. It saves predictions and runtime receipts privately. Keep benchmark inputs, model weights, original policy extracts, indices, references, grades and credentials in the authorised environment. Adding an illustrative example to the public site is a separate editorial change.

## Find the evidence

Kaggle links in this table require sign-in and explicit access to the named job. The public aggregate extracts omit row-level material.

| Finding | Public code and result | Private evidence |
| --- | --- | --- |
| Matched baseline covers 76 questions, 67 answerable and 9 unanswerable. At 0.5, 7/67 false refusals, 6/9 correct refusals, 70/76 parsed and 85/91 citations resolved. | [Scorer](cloud/d2000_evaluation/score.py) · [Paired metric CSV](reports/d2000_ministral3b_evaluation/paired_temperature_comparison.csv) | [Matched predictions and receipt](https://www.kaggle.com/code/scarletthe0116/d2000-matched-temperature-evaluation/output) |
| At 0.8, 2/67 false refusals, 5/9 correct refusals, 66/76 parsed and 93/94 citations resolved. This was a paired single-seed experiment. | [Temperature worker](cloud/d2000_evaluation/temperature.py) · [Paired metric CSV](reports/d2000_ministral3b_evaluation/paired_temperature_comparison.csv) | [Temperature comparison](https://www.kaggle.com/code/scarletthe0116/d2000-paired-temperature-sft-rag/output) |
| An automated review confirmed 39/67 fully correct at 0.5 and 42/67 at 0.8. Both had 37/67 fully correct and fully policy-supported. Each had 39/60 fully correct among questions answered at both settings. Eight shared pairs still had an unverifiable verdict. | [Blinded second review](cloud/d2000_evaluation/shared_correctness.py) · [Correctness aggregate](reports/d2000_ministral3b_evaluation/shared_correctness_aggregate.json) | [Paired evidence grades](https://www.kaggle.com/code/scarletthe0116/d2000-paired-temperature-evidence-regrade/output) · [Latest blinded review and nine-case queue](https://www.kaggle.com/code/scarletthe0116/d2000-shared-temperature-correctness/output) |
| On 63 candidates at 0.5, Qwen flagged 1/18 known incorrect or unsupported answers, preserved 37/37 confirmed correct and supported answers, and passed all 14 confirmed incorrect answers. These comparisons use the automated audit grades. | [Post-check scorer](cloud/d2000_evaluation/qwen_postcheck.py) · [Frozen rule](reports/d2000_ministral3b_evaluation/QWEN_POSTCHECK_PROMPT.md) · [Qwen aggregate](reports/d2000_ministral3b_evaluation/qwen_postcheck_aggregate.json) | [Decision-model output and policy examples](https://www.kaggle.com/code/scarletthe0116/d2000-qwen-postcheck/output) |
| Closed-choice topic scoring covered all 1,988 unique source records. These are LLM-assigned topics with semantic accuracy unmeasured. | [Topic scorer](reports/d1000_d2000_distribution_audit/topic_closed_choice.py) · [Aggregate topic CSV](reports/d1000_d2000_distribution_audit/topic_distribution_closed_choice.csv) | [Source audit notebook](https://www.kaggle.com/code/scarletthe0116/motor-d1000-d2000-source-mix-audit/output) |

The inherited parse rule counts a recognised refusal or at least one parseable citation. Correctness assesses the policy answer. Support assesses whether the supplied passages justify its material claims. Refusal behaviour is measured against benchmark answerability. Keep these denominators and the unresolved grades visible when citing results.

See the [source and execution notes](REPRODUCE.md) for the exact historical stages and known gaps.
