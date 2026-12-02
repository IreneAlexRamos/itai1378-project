# AI usage log - Irene Ramos - ITAI 1378

This is an individual project. Entries distinguish Irene's work from agent checks. ChatGPT/Codex helped with code and writing; Irene chose the topic, tested the original prototype, and is responsible for reviewing and presenting the work.

| Date | Assistance | Human review and saved evidence |
| --- | --- | --- |
| 2026-09-14 | ChatGPT helped plan GitHub structure, README, dataset approach, and Blueprint. | Irene selected the veterinary-inspired project and edited the original materials; Blueprint remains in docs/proposal.pdf. |
| 2026-10-12 | ChatGPT drafted pretrained EfficientNet-B0 inference code and explained image transforms. | Irene ran V1 in Colab with her own dog photograph; this version had no project fine-tuning. |
| 2026-10-12 | ChatGPT assisted with breed-to-AKC mapping and retaining unsupported-dog and non-dog scores. | Irene inspected dog and cat outputs; V1 remains in prototypes/v1/. |
| 2026-10-12 | ChatGPT suggested a provisional 50% threshold, missing-file checks, captions, and CSV export. | Irene tested eight selected photographs and saved results; these hand-picked cases are not held-out accuracy. |
| 2026-10-12 | ChatGPT supplied warm-up and timing code and drafted source and limitation notes. | Irene ran five warm-ups and 30 CPU model-forward passes averaging 0.0991 s; upload and preprocessing excluded. |
| 2026-10-13 | ChatGPT/Codex addressed professor feedback and prepared Stanford Dogs label review, split, training, and comparison workflow. | Original proposal and V1 history preserved; preparatory code alone did not establish V2 performance. |
| 2026-10-13 | AI-assisted workflow supported V2 training and saved-run evaluation. | v2_run04 report, 1,050-row prediction CSV, learning curves, and matrix document 90.19% V2 top-1 and 97.14% V1 top-1 on the same project test images. |
| 2026-11-25 | ChatGPT/Codex audited results, drafted inference and speaking guides, and rendered the 12-slide V2 deck. | Agent QA checked hashes and reproduced Sporting and Uncertain on CPU using the private checkpoint and original images. Irene later tested the V2 inference interface and recorded the final demonstration on December 2. |
| 2026-12-02 | ChatGPT/Codex reviewed repository evidence, slide content, documentation, and handoff. | Local workflow tests passed and saved metrics were rechecked. The checkpoint remains private. Irene completed and uploaded her narrated 3:39 demonstration on December 2; the Pug returned Toy at 99.7% and the Pekingese returned Uncertain with Working 34.2% and Toy 33.7%. Irene also recorded an approximately 7-minute slide presentation and provided its Google Drive link. Canvas submission remains Irene's action. |

Model output scores are not calibrated probabilities of correctness. V2 GPU timing measures only the model forward pass.
