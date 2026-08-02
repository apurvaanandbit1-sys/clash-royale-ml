# Clash Royale ML: Research & Experimentation Notebooks

This folder contains a suite of Jupyter Notebooks designed to guide you through the process of exploring, preprocessing, modeling, and interpreting Clash Royale matchup predictions. All notebooks are fully compatible with **Google Colab** and local environments.

---

## 1. Notebook Execution Order

For the best research experience, execute the notebooks in the following order:

| Step | Notebook Name | Description | Estimated Runtime (CPU) | Estimated Runtime (Colab GPU) |
|---|---|---|---|---|
| **00** | `00_Project_Overview.ipynb` | Project architecture, goal, and structure. | < 1 min | < 1 min |
| **01** | `01_Dataset_Exploration.ipynb` | Complete Exploratory Data Analysis (EDA) & plots. | 1-2 min | < 1 min |
| **02** | `02_Data_Pipeline.ipynb` | Chronological splitting & Siamese data augmentation. | < 1 min | < 1 min |
| **03** | `03_Feature_Engineering.ipynb` | Transforming raw decks into 12 dense properties. | < 1 min | < 1 min |
| **04** | `04_Baseline_Models.ipynb` | Classical model pipelines (XGBoost, RF, LR, MLP). | 3-5 min | 1-2 min |
| **05** | `05_Deep_Model.ipynb` | Siamese Deep Sets model training & evaluation. | 5-10 min | 2-3 min |
| **06** | `06_Experiments.ipynb` | Hyperparameter coordinate sweeps playground. | Variable | Variable |
| **07** | `07_Ablation_Studies.ipynb` | Dropping feature groups and model sub-components. | 5-10 min | 2-3 min |
| **08** | `08_Model_Interpretation.ipynb` | Dimensionality reduction (t-SNE/PCA) & embedding NN. | 1-2 min | < 1 min |
| **09** | `09_Final_Model.ipynb` | Loading production checkpoint and explaining predictions. | < 1 min | < 1 min |
| **10** | `10_Model_Improvement_Playground.ipynb` | Sandbox for testing new architectures (e.g. attention). | Variable | Variable |

---

## 2. Hardware & GPU Recommendations

- **Local Execution**: CPU is sufficient for Notebooks 00-03 and 08-09. A multi-core CPU is recommended for training GBDT baselines in Notebook 04.
- **Google Colab**:
  - We recommend using a **GPU instance** (T4 or higher) for **Notebook 05 (Deep Model)**, **Notebook 06 (Experiments)**, and **Notebook 07 (Ablation Studies)** to speed up backpropagation.
  - For Notebooks 00-03 and 08-09, standard CPU instances are perfectly adequate.

---

## 3. Dataset & Checkpoints Locations

- **Dataset**: `matches_with_features.parquet` (stored in the root of the repository).
- **Card Library**: `features/card_library.json` (defines mapping between card IDs, names, and attributes).
- **Checkpoints**:
  - Production model: `models/checkpoints/sprint13_matchup_model.pt` (used by Notebook 09 for final inference).
  - Best validation checkpoint: `models/checkpoints/best_validation.pt` (automatically saved during training).
  - Encoder test checkpoint: `models/checkpoints/sprint12_test_encoder.pt` (used for embedding analysis in Notebook 08).

---

## 4. How to Run in Google Colab

Every notebook contains a standardized setup block at the beginning. To run a notebook on Google Colab:

1. Open [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload the `.ipynb` file from this folder.
3. Uncomment and run the first cell (the Google Colab Setup block). This block will automatically:
   - Clone the git repository: `!git clone https://github.com/apurvaanandbit1-sys/clash-royale-ml.git`
   - Set the working directory: `%cd clash-royale-ml`
   - Install all required libraries: `!pip install -r requirements.txt`
4. If you have custom data or checkpoints saved in Google Drive, you can uncomment and run:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
5. You are ready to execute the cells!
