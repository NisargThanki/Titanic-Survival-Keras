# Titanic Survival Prediction with a Keras Neural Network 🚢

A TensorFlow/Keras project that predicts whether a Titanic passenger survived, then **improves the model step by step with eight deep learning techniques**, testing each one on its own and comparing the final model against a plain baseline.

Built for **INFO-6146 TensorFlow & Keras with Python** at Fanshawe College.

## Results (unseen test set)

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Baseline (16-8-1 network, no techniques) | 0.761 | 0.711 | 0.628 |
| **Final model** | **0.813** | **0.861** | 0.608 |

The final model improved **accuracy by 5.2 points and precision by 15 points** on the test set, with no sign of overfitting (train 0.848 vs validation 0.858). The test set was used only once, at the very end.

## What I tested

Each technique was tested on its own, changing one setting at a time (fixed seed 42, 100 epochs):

| Technique | Values tested | Kept |
|---|---|---|
| Batch size | 16, 32, 64, full batch | **64** (biggest single gain) |
| Dropout | 0.1, 0.2, 0.3 | **0.2** |
| Batch normalization | momentum 0.80, 0.90, 0.99 | **Yes** |
| Early stopping | patience 5, 10, 15 | **Yes** |
| L1 regularization | 0.001, 0.01, 0.05 | **0.001** |
| L2 regularization | 0.001, 0.01, 0.05 | **0.01** |
| Learning rate | 0.0001, 0.001, 0.01 | **0.001** |
| Optimizer | Adam, SGD, RMSprop | **Adam** |

**Final architecture:** Dense 16 → BatchNorm → ReLU → Dropout 0.2 → Dense 8 → BatchNorm → ReLU → Dropout 0.2 → Dense 1 (sigmoid), with L1 + L2 regularization and early stopping.

## Data and preprocessing

- Kaggle Titanic training set: 891 passengers, imbalanced target (38% survived), so accuracy, precision and recall are all reported.
- 7 features: Age, SibSp, Parch, Fare, Pclass, Sex, Embarked.
- Stratified 70 / 15 / 15 split (train / validation / test).
- Scikit-learn `ColumnTransformer`: median imputation + standard scaling for numbers, most-frequent imputation + one-hot encoding for categories. Fitted on the training set only to avoid data leakage.

## Tech stack

Python · TensorFlow · Keras · scikit-learn · pandas · NumPy · Matplotlib

## Files

- `INFO6146_TensorFlow_Keras_Final_Project.ipynb` – full notebook: preprocessing, experiments, final model
- `project_report.pdf` – written report with convergence plots and tables
- `results/` – plots and result tables
- `data/` – Kaggle Titanic CSV files

## Run it

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
jupyter notebook INFO6146_TensorFlow_Keras_Final_Project.ipynb
```
