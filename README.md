# Project 10: City-vs-Highway Signatures: Detecting Hybrids with Support Vector Machines

This project uses Support Vector Machines (linear and RBF kernel) for an imbalanced binary classification problem: can a vehicle's fuel-economy "signature" reveal that it is a hybrid? This is **Project 10 of 15** in my Machine Learning portfolio, which uses one dataset throughout.

![Decision boundary](results/figures/chart5_decision_boundary.png)

## 1. Project Overview

| | |
|---|---|
| **Question** | Hybrids recover energy when braking, so their city MPG is often close to or above their highway MPG. Can an SVM learn this signature? |
| **Target** | `is_hybrid` = 1 if `atvType` is "Hybrid", otherwise 0 |
| **Models** | DummyClassifier, LinearSVC, SVC(kernel="rbf"); all with StandardScaler in a Pipeline and `class_weight="balanced"` |
| **Tuning** | GridSearchCV over C (0.1, 1, 10, 100) and gamma ("scale", 0.01, 0.1, 1), scoring = average precision, on a **15,000-row stratified subsample** of the training data |
| **Metrics** | Precision, recall, F1, PR-AUC; PR curve; C/gamma heatmap; 2-D decision boundary |
| **Tools** | Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook |
| **Notebook** | [`notebooks/10_svm_hybrid_detection.ipynb`](notebooks/10_svm_hybrid_detection.ipynb) |

## 2. Dataset

- **Source:** U.S. EPA and U.S. DOE, [FuelEconomy.gov](https://www.fueleconomy.gov/feg/download.shtml)
- **File:** `vehicles.csv.zip`, downloaded on 28 Nov 2026 (50,744 rows x 84 columns)
- **Used here:** 27,901 gasoline vehicles, model years 2000-2026, with `atvType` empty (conventional) or "Hybrid". EVs, plug-in hybrids, flex-fuel, diesel, CNG and bi-fuel vehicles are removed; 2027 is excluded because it is incomplete.
- **Class balance:** **1,794 hybrids (6.4%)**, a strongly imbalanced problem.
- **Features:** `city08`, `highway08`, `comb08`, **`city_hwy_ratio` = city08 / highway08** (engineered), `displ`, `cylinders`, `year`, `vehicle_type` (5 groups from `VClass`)
- **License:** public domain (U.S. government data). This project is not endorsed by EPA or DOE.

The full dataset is not stored in this repository. Download it with `python src/download_data.py`. A 500-row sample is included in `data/sample/`. See [`data/README.md`](data/README.md).

## 3. Key Concepts (in simple words)

| Concept | What it means |
|---|---|
| **SVM** | Finds the boundary that separates the two classes with the **widest possible "street"** between them. |
| **Margin** | The width of that street: the distance from the boundary to the closest points. |
| **Support vectors** | The points on the edge of the street or inside it. Only they decide where the boundary goes. |
| **C** | How strictly the SVM tries to classify every training point. Small C = wide street, more mistakes allowed (simpler). Large C = narrow street, fewer training mistakes (more complex, can overfit). |
| **Kernel trick** | Lets the SVM act *as if* the data were in a higher-dimensional space, where a straight cut exists. In the original space this becomes a **curved boundary**. |
| **RBF kernel and gamma** | RBF measures closeness between points. gamma = how far one point's influence reaches. Small gamma = smooth boundary; large gamma = wiggly boundary that can overfit. |
| **Why scaling is essential** | SVMs use distances, so without scaling, big-number features (`year` ≈ 2000-2026) would dominate small ones (`city_hwy_ratio` ≈ 0.5-1.3). |
| **`class_weight="balanced"`** | Makes mistakes on the rare hybrids count more. |
| **Decision function** | The SVM's score (signed distance to the boundary). `predict()` uses 0 as the threshold; the PR curve uses all thresholds. |
| **PR-AUC (average precision)** | Precision averaged over all recall levels; random = the hybrid share (≈ 0.05). |

## 4. Steps

1. **Load** and **clean** the data: replace `""` and `-1` with `NaN`.
2. **Filter** to gasoline vehicles (conventional or hybrid), 2000-2026.
3. **Create the target** `is_hybrid` and check the class balance.
4. **Engineer** `city_hwy_ratio` and compare it between hybrids and normal vehicles.
5. **Split** by `baseModel` (80/20, `random_state=42`): 22,534 training rows (1,517 hybrids) and 5,367 test rows (**277 hybrids**).
6. **Pipeline:** median imputation + StandardScaler for numbers, one-hot encoding for `vehicle_type`.
7. **Tune** the RBF SVC (C × gamma) and LinearSVC (C) with GridSearchCV (5-fold group CV, average precision) on a **15,000-row stratified subsample** of the training data. This saves CPU time, because RBF SVM training time grows roughly with the square of the number of rows.
8. **Retrain** the best models on the full training data and **evaluate once** on the test set.
9. **Visualise** a linear vs RBF decision boundary on 2 features (`city_hwy_ratio`, `displ`).

## 5. Leakage Control

| Excluded column | Why it leaks |
|---|---|
| `atvType` | the target is made from it |
| `model` | model names often contain **"Hybrid"** |
| `eng_dscr` | engine notes can mention "HYBRID" or the electric motor |
| `startStop` | hybrids almost always have start-stop: **1,787 of 1,794** hybrids have "Y" |

## 6. Results

### The signature

![Ratio distribution](results/figures/chart1_ratio_distribution.png)

| Group | Median city_hwy_ratio | Share with ratio ≥ 1.0 |
|---|---|---|
| Normal vehicles | 0.727 | 0.2% |
| Hybrids | 0.848 | 28.0% |

- "Full" hybrids (mostly Toyota and Lexus) often have city MPG ≥ highway MPG.
- Many "mild" hybrids (e.g. Saturn Vue/Aura Hybrid, Chevrolet Malibu Hybrid) overlap with normal cars.

### Grid search (5-fold group CV on the subsample, PR-AUC)

![Grid search heatmap](results/figures/chart2_grid_search_heatmap.png)

| C \ gamma | scale | 0.01 | 0.1 | 1 |
|---|---|---|---|---|
| 0.1 | 0.725 | 0.681 | 0.740 | 0.542 |
| 1 | 0.761 | 0.740 | 0.782 | 0.516 |
| 10 | 0.745 | 0.809 | 0.765 | 0.501 |
| **100** | 0.748 | **0.821** | 0.764 | 0.488 |

- gamma = 1 overfits for every C.
- Best: **C = 100, gamma = 0.01** (at the edge of the grid).
- LinearSVC: best C = 0.1, CV PR-AUC 0.664.

### Test results (5,367 vehicles of unseen car models, 277 hybrids)

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Dummy (always "not hybrid") | 0.000 | 0.000 | 0.000 | 0.052 |
| LinearSVC (C = 0.1) | 0.209 | 0.859 | 0.336 | 0.527 |
| **RBF SVC (C = 100, gamma = 0.01)** | **0.357** | **0.892** | **0.510** | **0.731** |

![Precision-Recall curves](results/figures/chart3_precision_recall_curves.png)

![Confusion matrices](results/figures/chart4_confusion_matrices.png)

- The RBF SVM finds 247 of 277 hybrids, with 444 false alarms. The LinearSVC finds 238, with 901 false alarms.
- Both favour recall, because of `class_weight="balanced"`.
- The RBF PR curve keeps precision 1.0 up to about 40% recall: these are the obvious full hybrids.
- The RBF model uses 4,889 support vectors (about 22% of the training rows).

### Linear vs RBF boundary on 2 features (`city_hwy_ratio`, `displ`)

| Kernel | Support vectors | Test PR-AUC (2 features only) |
|---|---|---|
| Linear | 2,120 | **0.456** |
| RBF (C = 100, gamma = "scale") | 1,686 | 0.357 |

- The linear boundary is almost the rule **"ratio > 0.8 = hybrid"**.
- The RBF boundary bends into islands around small groups of training points, which is **overfitting**, so it does worse on the test set.

## 7. Key Findings

1. **The city/highway signature is real but incomplete:** 28% of hybrids have city MPG ≥ highway MPG (vs 0.2% of normal cars), but many mild hybrids overlap with normal cars.
2. **The tuned RBF SVM is the best model:** PR-AUC 0.731 vs 0.527 (LinearSVC) and 0.052 (random). It finds 89% of hybrids, with low precision (0.357) because of the class weighting.
3. **C and gamma control flexibility together:** gamma = 1 overfits (CV PR-AUC ≈ 0.5). The best setting was a large C with a smooth gamma (C = 100, gamma = 0.01).
4. **More flexible is not always better:** on 2 features, the RBF boundary overfit and lost to a straight line (0.357 vs 0.456).

## 8. Conclusion

- SVMs separate classes with the widest margin, and kernels allow curved boundaries. Scaling is essential because SVMs work with distances.
- With one engineered feature and careful tuning, the RBF SVM detected most hybrids from fuel-economy and engine data alone.
- **Limitations:**
  - tuning used a 15,000-row subsample;
  - the best C lies at the edge of the grid;
  - the decision threshold was not tuned, so precision is low;
  - mild hybrids are hard to separate from normal cars;
  - the results come from one train/test split.
- **Next:** Project 11, Gradient Boosting with temporal validation.

## 9. How to Run

### Option A: VS Code (on your computer)

```bash
git clone https://github.com/ehsanaiverse/ml-project-10-svm-hybrid-detection.git
cd ml-project-10-svm-hybrid-detection
python -m venv .venv
.venv\Scripts\activate            # on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
```

Then open `notebooks/10_svm_hybrid_detection.ipynb` in VS Code (with the Python and Jupyter extensions installed), select the `.venv` kernel, and click **Run All**. The grid search takes about 1-2 minutes on a laptop CPU.

### Option B: Google Colab

1. In Colab, choose **File -> Open notebook -> GitHub** and open `notebooks/10_svm_hybrid_detection.ipynb` from this repository.
2. Insert a new code cell at the very top, paste the following, and run it:

```
!git clone https://github.com/ehsanaiverse/ml-project-10-svm-hybrid-detection.git
%cd ml-project-10-svm-hybrid-detection
!python src/download_data.py
%cd notebooks
```

3. Choose **Runtime -> Run all**. No GPU is needed.

**Quick test without downloading:** set `USE_SAMPLE = True` in Step 2 of the notebook to use the 500-row sample. Note that the sample has fewer than 15,000 rows and very few hybrids, so the subsample step in Step 9 will not work as written. The sample is mainly for looking at the data.

## Repository Structure

```
ml-project-10-svm-hybrid-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 10_svm_hybrid_detection.ipynb
├── src/
│   └── download_data.py
├── data/
│   ├── README.md
│   ├── raw/                         # full dataset goes here (not uploaded to GitHub)
│   └── sample/
│       └── vehicles_sample_500.csv
└── results/
    └── figures/                     # the 5 charts
```

## Attribution

Data: U.S. EPA / U.S. DOE, FuelEconomy.gov (public domain).
Author: Ehsan Ullah, BS Artificial Intelligence, Machine Learning course project, 2026.
