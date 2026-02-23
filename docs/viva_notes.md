# Viva Notes (Quick Revision)

## 1. Why this topic?
Soft biometrics like ethnicity can support research in image retrieval and human-centric analytics. The paper compares efficient CNN models, which is practical for academic reproduction.

## 2. Why center crop?
The paper focuses on the central face region to reduce irrelevant background and improve efficiency.

## 3. Why two models?
To compare a lightweight baseline (`model_a`) with a stronger transfer-learning model (`model_b`) under the same preprocessing and training conditions.

## 4. Which metrics did you use?
Accuracy, precision, recall, F1-score, and confusion matrix. Accuracy alone is insufficient for potentially imbalanced classes.

## 5. Why does transfer learning help?
Pretrained backbones already capture robust visual features, so fine-tuning converges faster and usually gives better results.

## 6. Key limitations?
Bias, fairness concerns, sensitivity to dataset shifts, and ethical risks in biometric classification.

## 7. What can improve this work?
Class balancing, fairness-aware evaluation, stronger augmentation, and cross-dataset testing.
