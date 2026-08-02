# Clash Royale ML: Notebook Reproducibility Audit

This document provides a systematic review of the reproducibility of each notebook in the research suite. 

---

## 1. Reproducibility Status Table

| Notebook Name | Reproducibility Status | Requirements to Run | Notes / Dependencies |
|---|---|---|---|
| `00_Project_Overview.ipynb` | **Fully Reproducible** | None | Purely informational; prints repository configuration YAMLs. |
| `01_Dataset_Exploration.ipynb` | **Fully Reproducible** | `matches_with_features.parquet` | Visualizes the real production dataset statistics. |
| `02_Data_Pipeline.ipynb` | **Fully Reproducible** | `matches_with_features.parquet` | Runs splitting and demonstrates Siamese deck swaps. |
| `03_Feature_Engineering.ipynb` | **Fully Reproducible** | `features/card_library.json`, `features/knowledge/card_knowledge.json` | Uses the production `FeatureEngine` on landmark decks. |
| `04_Baseline_Models.ipynb` | **Requires Training** | Scikit-learn, XGBoost, LightGBM, CatBoost | Fits GBDT and linear classifiers on the data before plotting. Training is fast (~1-2 minutes). |
| `05_Deep_Model.ipynb` | **Fully Reproducible** *(for inference)* / **Requires Retraining** *(for fitting)* | `models/checkpoints/sprint13_matchup_model.pt` | Can immediately load the production checkpoint for evaluation and custom predictions. The training cells require execution to retrain. |
| `06_Experiments.ipynb` | **Requires Training** | Configured hyperparameters | Runs a training coordinate sweep from scratch. |
| `07_Ablation_Studies.ipynb` | **Requires Training** | Model components | Fits multiple ablated architectures to calculate degradation. |
| `08_Model_Interpretation.ipynb` | **Fully Reproducible** | `models/checkpoints/sprint13_matchup_model.pt` (or `best_validation.pt`) | Inspects card embeddings weights directly from the production checkpoint. |
| `09_Final_Model.ipynb` | **Fully Reproducible** | `models/checkpoints/sprint13_matchup_model.pt` | Evaluates deck matchup win predictions and side-by-side explanations. |
| `10_Model_Improvement_Playground.ipynb` | **Playground Template** | Custom user implementations | Empty placeholders for future research (e.g. self-attention). |

---

## 2. Reconstruction of Historical Results & Limitations

- **Rotational Invariance of Deep Sets Embeddings**:
  When retraining the Siamese Deep Sets model from scratch (Notebook 05, 06, or 07), the resulting card embeddings might map to different 16-D coordinates than the ones in the production checkpoint (`sprint13_matchup_model.pt`). This is due to the permutation-invariant average pooling, which is rotationally invariant. While the classification performance (accuracy/AUC) is fully reproducible, the specific 2D coordinates in t-SNE or PCA (Notebook 08) will look different across training runs unless you initialize from the frozen checkpoint weights.
- **Symmetry Augmentation Randomness**:
  Because symmetry data augmentation (Notebook 02/05) utilizes a randomized binomial swap probability (e.g., `augment_prob = 0.5`), minor deviations in loss and accuracy curves (~0.1%) can occur unless the exact PyTorch and NumPy seed generators are set to 42. Setting `seed = 42` guarantees identical dataloader batch sequencing.
- **Temporal Split Integrity**:
  The chronological split (70/15/15) is fully reproducible because it depends strictly on the `battle_time` column in `matches_with_features.parquet`. There is no leakage or random shuffling across splits.
