# Intracranial hemorrhage detection on head CT

**Healthcare ML · Medical imaging · PyTorch**

How much does a pretrained medical imaging model gain when it can adapt its deeper layers to head CT? I trained a RadImageNet ResNet-50 on a sample of **50,000 CT slices from 17,264 patients** to predict five hemorrhage subtypes and an overall hemorrhage label.

For the overall label, validation ROC-AUC rose from **0.7639 to 0.8462** across experiments. The selected model reached **0.8532 ROC-AUC on held-out patients**, with slice-level recall of **51.4%** at the validation-selected threshold. That recall limits the model's usefulness for screening. This is a research project with no clinical validation.

[Explore the notebook](hemorrhage_detection.ipynb) · [Compare validation runs](results/validation.csv) · [Inspect test metrics](results/test.csv)

## How I trained the model

I converted DICOM pixels to Hounsfield units and stacked brain, blood and soft-tissue windows as three input channels. I grouped slices by patient before splitting the sample so that no patient appeared in multiple partitions.

| Partition | Patients | CT slices |
| --- | ---: | ---: |
| Training | 12,084 | 34,963 |
| Validation | 2,590 | 7,408 |
| Held-out test | 2,590 | 7,629 |

I first trained only the classifier. For the second run I restarted from pretrained weights and added horizontal flips, small rotations, translations and scale changes during training. I then unfroze successive ResNet blocks, starting each stage from the previous stage's best checkpoint.

| Experiment | Trainable layers and learning rates | Epochs | Best validation loss |
| --- | --- | ---: | ---: |
| Frozen baseline | Head 1e-3 | 5 | 0.17181 |
| Frozen with augmentation | Head 1e-3 | 10 | 0.17048 |
| Fine-tuning I | Layer 4 at 1e-5, head 1e-4 | 5 | 0.16433 |
| Fine-tuning II | Layer 3 at 5e-6, layer 4 at 1e-5, head 1e-4 | 5 | **0.14719** |

The smaller learning rates let earlier layers adapt more gradually. The largest drop in validation loss occurred after unfreezing layer 3. Training duration also varied, so these runs cannot isolate the effect of augmentation or unfreezing alone. One training image was skipped per reported fine-tuning epoch. All test images were evaluated.

## Where fine-tuning helped

| Validation ROC-AUC | Frozen | Augmented | Fine-tuned |
| --- | ---: | ---: | ---: |
| Any hemorrhage | 0.7639 | 0.7682 | **0.8462** |
| Epidural | 0.8043 | **0.8306** | 0.8165 |
| Intraparenchymal | 0.7771 | 0.7817 | **0.8777** |
| Intraventricular | 0.8141 | 0.8193 | **0.9158** |
| Subarachnoid | 0.7164 | 0.7243 | **0.8228** |
| Subdural | 0.7580 | 0.7621 | **0.8058** |

Fine-tuning improved five of six labels over the augmented model. Epidural hemorrhage was the exception, with just 29 positive validation slices. On the test set, its ROC-AUC of 0.8332 came with average precision of only 0.0586 across 33 positive slices and 7,596 negatives.

## Choosing an operating threshold

I selected epoch 5 of the second fine-tuning stage by validation loss. At a cutoff of 0.5, the model detected only 23.58% of positive validation slices for any hemorrhage. I used the validation precision-recall curve to maximize F1 separately for each label, then evaluated the fixed thresholds on held-out patients.

| Test label | ROC-AUC | Average precision | Threshold | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Any hemorrhage | 0.8532 | 0.5734 | 0.2430 | 0.5317 | 0.5142 | 0.5228 |
| Epidural | 0.8332 | 0.0586 | 0.0460 | 0.1613 | 0.1515 | 0.1562 |
| Intraparenchymal | 0.8751 | 0.3551 | 0.1941 | 0.4403 | 0.3815 | 0.4088 |
| Intraventricular | 0.9126 | 0.4214 | 0.1450 | 0.4433 | 0.4667 | 0.4547 |
| Subarachnoid | 0.8191 | 0.2310 | 0.1235 | 0.2801 | 0.3641 | 0.3166 |
| Subdural | 0.8085 | 0.1810 | 0.1107 | 0.2028 | 0.4034 | 0.2699 |

Each prediction covers one slice. The next experiment I would run is an equal-budget comparison of single-slice inputs and adjacent slices, with patient-level bootstrap intervals to quantify uncertainty.

## Reproduce the experiment on Kaggle

1. Import [the notebook](hemorrhage_detection.ipynb) and attach the [RSNA competition data](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection) after accepting its access terms.
2. Enable GPU acceleration and Internet access for package installation and the [RadImageNet](https://doi.org/10.1148/ryai.210315) weights.
3. Run all cells in order. Allow several hours. Save the working directory at /kaggle/working/brain_bleed_project before ending the session if you need to resume.
4. Keep patient manifests, image previews and checkpoints local. The repository retains aggregate tables from the original Kaggle run. The CSVs contain rounded values, so use the notebook's full-precision thresholds for evaluation.

**Author** Muhammad Huzaifa Ali · [GitHub](https://github.com/huzaifa-huzi-ali)
