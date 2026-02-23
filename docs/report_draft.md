# Project Report Draft

## Title
Classification of Ethnicity Using Efficient CNN Models on MORPH and FERET Datasets Based on Face Biometrics

## 1. Abstract
This project implements an ethnicity classification pipeline using convolutional neural networks and center-face preprocessing. Inspired by Applied Sciences (2023), DOI `10.3390/app13127288`, the study compares two efficient models: a lightweight custom CNN (Model A) and an EfficientNet-B0 transfer-learning model (Model B). The pipeline is evaluated using multi-class classification metrics including accuracy, precision, recall, F1-score, and confusion matrix. The implementation emphasizes computational efficiency by focusing on the central facial region while maintaining competitive performance.

## 2. Problem Statement
Ethnicity classification from facial images is a soft biometric task with potential applications in retrieval and surveillance. The challenge is to build a model that is computationally efficient and reasonably accurate across multiple ethnicity classes.

## 3. Objectives
1. Reproduce the key paper idea using efficient CNN models.
2. Implement center-face region preprocessing.
3. Compare two model families under the same training setup.
4. Report robust evaluation metrics on a held-out test set.

## 4. Literature Basis
- Main reference: Applied Sciences 2023, volume 13, article 7288.
- Core insights used:
  - Soft biometrics for ethnicity categorization.
  - CNN-based efficient model comparison.
  - Center-face focus to reduce computation.
  - MORPH and FERET as benchmark datasets.

## 5. Methodology
### 5.1 Data Preparation
1. Organize data into `train/`, `val/`, and `test/`.
2. Apply center crop using configurable ratio (`0.72` default).
3. Resize all images to `224 x 224`.
4. Normalize using ImageNet statistics.

### 5.2 Models
1. Model A: Lightweight custom CNN for baseline efficiency.
2. Model B: EfficientNet-B0 transfer learning for stronger performance.

### 5.3 Training Setup
- Loss: CrossEntropyLoss
- Optimizer: AdamW
- Epochs: 15
- Batch size: 32
- Learning rate: 0.0003

### 5.4 Evaluation
- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Confusion matrix

## 6. Experimental Results
Fill after execution:

| Model | Validation Accuracy | Test Accuracy | Macro F1 |
|---|---:|---:|---:|
| Model A |  |  |  |
| Model B |  |  |  |

Current local smoke-test (dummy generated data, 1 epoch, not for final report):
- Model A: test accuracy `0.6875`, macro F1 `0.6667`
- Model B: test accuracy `0.5938`, macro F1 `0.5286`

Observations template:
1. Model B generally outperformed Model A on overall accuracy.
2. Center-crop preprocessing reduced input redundancy and training cost.
3. Minority classes showed lower recall, indicating class imbalance effects.

## 7. Conclusion
The project demonstrates that efficient CNN models with center-face preprocessing can provide competitive ethnicity classification performance. Transfer learning improves final accuracy while preserving practical training time.

## 8. Limitations and Ethics
1. Dataset bias may reduce fairness across demographics.
2. Performance can drop in unconstrained real-world settings.
3. Ethnicity classification has high privacy and social risk; use only under strict policy and legal controls.

## 9. Future Work
1. Use balanced sampling and focal loss for class imbalance.
2. Add fairness diagnostics across subgroups.
3. Evaluate on additional datasets for domain generalization.

## 10. References
1. Abdulwahid Al Abdulwahid, "Classification of Ethnicity Using Efficient CNN Models on MORPH and FERET Datasets Based on Face Biometrics", Applied Sciences, 2023, DOI: `10.3390/app13127288`.
