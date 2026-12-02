# Gnasher Group

Irene Ramos · HCC ITAI 1378 · Tier 1

Gnasher Group predicts an AKC group or returns Uncertain from a single dog photo. V2 trains a seven-output EfficientNet-B0 in PyTorch and Torchvision. The project preserves its original [Midterm Blueprint](docs/proposal.pdf) and [V1 prototype](prototypes/v1/README.md).

**Flow** · Photo → RGB and EfficientNet transforms → seven scores → leading group or Uncertain → top two candidates.

## Run the final demo

Open the [inference-only notebook](notebooks/Gnasher_Group_Inference.ipynb) in [Colab](https://colab.research.google.com/github/IreneAlexRamos/itai1378-project/blob/main/notebooks/Gnasher_Group_Inference.ipynb). Upload the original v2_run04 `best.pt` from your private Drive or point the notebook to your Drive copy. The owner or a specifically authorized viewer must be signed in. The threshold ships in the repository and the notebook checks the checkpoint SHA-256 before loading. Then upload one dog photo. A previous CPU check with the verified checkpoint reproduced the two benchmark examples in the recording guide; this audit did not rerun model inference. Course reviewers can inspect the saved [training notebook](notebooks/Gnasher_Group_Training.ipynb) and use the [V1 backup](prototypes/v1/README.md). See the [recording guide](docs/demo-recording.md).

**Narrated 3–5 minute demo** · [Watch the final demonstration (3:39)](https://drive.google.com/file/d/1uvPSsSBXHVt16BdtcpJZZ5wPZEB4tkhF/view?usp=drive_link). Recorded December 2, 2026. The Drive file is configured for anyone with the link to view; signed-out playback should be checked before Canvas submission.

### Live demonstration results

| Test photo | Expected AKC group | Leading scores | Final decision |
|---|---|---|---|
| Pug | Toy | Toy 99.7%; Non-Sporting 0.2% | Toy (correct) |
| Pekingese | Toy | Working 34.2%; Toy 33.7% | Uncertain (below 50% threshold) |

These two illustrative CPU inference tests are separate from the held-out benchmark.

## Data and engineering

Stanford Dogs supplied 20,580 photos across 120 breeds. The run selected 7,000 images from the AKC group mapping after exact-byte duplicate handling. A custom group-stratified 70/15/15 split used 4,900 training, 1,050 validation and 1,050 test examples. V2 trained the head for 3 epochs and fine-tuned the last 3 feature blocks for 5. Validation selected the checkpoint and a 0.50 abstention threshold. See [dataset details](data/README.md), [run provenance](results/v2_run04/README.md), and the [AI usage log](docs/AI_usage_log.md).

## Blueprint targets and measured results

| Target | Saved result |
|---|---|
| At least 85% accuracy on unseen test photos | V2 reached 90.19% top-1 and 89.43% final-decision accuracy on 1,050 photos held out from this project's fine-tuning. ImageNet pretraining overlap remains possible. |
| Average prediction in under one second on Colab GPU | Average model forward was 8.12 ms on Tesla T4, 30 measured passes after five warmups. Full upload-to-decision timing was not measured. |
| Confusion matrix and review of 3–5 mistakes | [Decision matrix](results/v2_run04/confusion_with_uncertain.png) and [failure review](results/v2_run04/README.md#failure-review). |

| Paired test measure | V1 | V2 |
|---|---:|---:|
| Top-1 accuracy | 97.14% | 90.19% |
| Final accuracy including abstentions | 94.38% | 89.43% |
| Coverage | 96.00% | 97.81% |
| Abstentions | 42 | 23 |

V2 answered more often, with lower accuracy on the shared benchmark. The comparison does not isolate why. The pretrained breed vocabulary aligns with this dataset, and potential pretraining overlap and near-duplicates limit interpretation. Image-level splitting can place photos of the same breed in multiple splits. The seven-output model has no non-dog class and its scores can be high on a wrong input. V1's original hand-picked 6/7 dog demo and CPU benchmark are separate from this paired test.

## What changed

V1 used unmodified ImageNet scores mapped from breeds to groups as a working baseline. V2 returned to the Blueprint’s Stanford Dogs training plan and made threshold selection and test evaluation explicit. The final comparison preserves both runs. [Earlier project notes](https://github.com/IreneAlexRamos/itai1378-project/blob/2e5492c/README.md) describe the original progression.

## Presentation

- [Narrated slide presentation (approximately 7 minutes)](https://drive.google.com/file/d/1-RstxfAIr4F4qOzrZ5GCcfMkixa70Zrc/view) — separate from the 3:39 live system demo. The assignment calls for a 10-minute presentation for online asynchronous sections.\n
- [Final 12-slide PDF supplied by Irene for Canvas](docs/FP_Ramos_Irene_ITAI1378.pdf)
- [Editable PowerPoint (earlier separately edited version; PDF above is the submission copy)](docs/FP_Ramos_Irene_ITAI1378.pptx)
- [Ten-minute speaking script](docs/presentation-script.md)
