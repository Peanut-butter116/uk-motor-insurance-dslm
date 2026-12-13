# Weekly research presentations

These are historical updates from Sijia He’s Tech Mahindra Makers Lab internship. Select a PowerPoint and choose **Download raw file** to use Presenter View. For the final findings, start with the [approved final presentation](../deliverables/TechM_Presentation.pptx), [white paper](../deliverables/TechM_White_Paper.docx) and [internship report](../deliverables/TechM_Internship_Report.docx).

| Period | Slides | What to look for |
| --- | --- | --- |
| Week 2, 11–12 October | [Editable slides](Week_02_Progress.pptx) and [meeting PDF](Week_02_Meeting.pdf) | Initial retrieval and fine-tuning comparison. The meeting PDF is dated one day later. |
| Week 3, 21 October | [Progress slides](Week_03_Progress.pptx) | Data preparation, initial benchmarking and preliminary grading. The sample training record is fictional. |
| 3 November | [D1000 results](2026-11-03_D1000_Results.pptx) | Three models and four configurations. Scores use the available early judgements. |
| November | [D1500 progress](2026-11_D1500_Progress.pptx) | Training set expansion, refusal behaviour and grading limitations. |
| December | [Accuracy summary](2026-12_Accuracy_Summary.pptx) | Six-slide overview of temperature and decision model results. |
| December | [Full weekly update](Sijia_week9_progress.pptx) | Paired review, additional attempts and Qwen checks. The supplied filename says week 9 and its cover says week 11. These are the same update. |

The archive keeps the meeting versions rather than every intermediate draft. The Week 3 public copy labels the fictional record and points to the data catalogue. The full December copy omits private case identifiers and policy amounts. Earlier plans and preliminary scores reflect what was known at the time.

## Reading the figures

Use the [paired review](../reports/d2000_ministral3b_evaluation/shared_correctness_aggregate.json) for confirmed correctness and evidence support, and the [Qwen results](../reports/d2000_ministral3b_evaluation/qwen_postcheck_aggregate.json) for the offline checker. Earlier partial-credit scores are not directly comparable with final counts.

The [13 December scoring check](../reports/d2000_ministral3b_evaluation/refusal_scoring_sensitivity.md) recognised one additional correct refusal per temperature. The gap stayed at one question. This check did not regrade correctness, evidence support or Qwen decisions. The archived slides use the original scoring.
