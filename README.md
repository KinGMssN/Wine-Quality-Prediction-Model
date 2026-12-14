<div align="center">

<img src="assets/banner.svg" alt="Wine Quality Prediction banner" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-4C9BE8?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-92.8%25-06D6A0?style=for-the-badge)

### 🍷 *Can a handful of lab measurements tell us whether a wine is good?*

**A machine-learning project that predicts whether a red wine is _Good_ or _Bad_ from its physicochemical properties, using a Random Forest classifier.**

[📖 Overview](#-overview) •
[📊 Dataset](#-dataset) •
[🔬 Insights](#-exploratory-data-analysis) •
[🧠 Model](#-model--methodology) •
[🏆 Results](#-results) •
[⚠️ Limitations](#%EF%B8%8F-limitations) •
[🚀 Future Scope](#-future-scope)

</div>

---

## 📖 Overview

Wine experts judge quality by taste, smell and experience, which is slow, subjective and expensive. This project asks a simple question: **can the chemistry of a wine alone predict its quality?**

Using the classic **Red Wine Quality** dataset (1,599 wines, 11 chemical measurements each), the notebook walks through a complete, beginner-friendly machine-learning workflow:

- 🔍 **Explore** the data with statistics, count plots, bar plots and a correlation heatmap
- 🏷️ **Convert** the 0-10 quality score into a simple **Good / Bad** label
- ✂️ **Split** the data into training and testing sets
- 🌲 **Train** a Random Forest classifier
- 🎯 **Evaluate** it with accuracy, then use it on a brand-new wine

<div align="center">
<img src="assets/pipeline.svg" alt="Project pipeline" width="100%"/>
</div>

---

## ✨ Highlights

| | |
|---|---|
| 🧪 **11 input features** | Acidity, sugar, chlorides, sulfur dioxide, density, pH, sulphates, alcohol and more |
| 🍇 **1,599 wines** | No missing values, so the data is clean and ready to model |
| 🌲 **Random Forest** | An ensemble of decision trees that vote on the final answer |
| 🎯 **92.8% test accuracy** | On 320 wines the model has never seen |
| 🔮 **Live prediction** | Feed in 11 numbers and get *Good Quality Wine* or *Bad Quality Wine* |

---

## 📊 Dataset

The notebook uses **`winequality-red.csv`**, the red-wine subset of the well-known *Wine Quality* dataset from the UCI Machine Learning Repository (Cortez et al., 2009), also available on Kaggle.

| Property | Value |
|---|---|
| 📐 Shape | **1,599 rows × 12 columns** |
| 🕳️ Missing values | **None** (verified with `isnull().sum()`) |
| 🎯 Target | `quality`, a score from 3 to 8 in this data (mean ≈ 5.64) |
| 🔢 Features | 11 numeric physicochemical measurements |

<details>
<summary><b>🧬 Click to see all 11 features</b></summary>

<br/>

| # | Feature | What it means |
|:-:|---|---|
| 1 | `fixed acidity` | Non-volatile acids (e.g. tartaric) that give wine its tartness |
| 2 | `volatile acidity` | Acetic acid; too much gives an unpleasant vinegar taste |
| 3 | `citric acid` | Adds freshness and flavour |
| 4 | `residual sugar` | Sugar left after fermentation |
| 5 | `chlorides` | Salt content |
| 6 | `free sulfur dioxide` | Free SO₂ that prevents microbial growth and oxidation |
| 7 | `total sulfur dioxide` | Free + bound SO₂ |
| 8 | `density` | Related to alcohol and sugar content |
| 9 | `pH` | Acidity level (lower = more acidic) |
| 10 | `sulphates` | A wine additive that acts as an antimicrobial and antioxidant |
| 11 | `alcohol` | Alcohol percentage by volume |

</details>

> 📥 **Note:** the dataset file is not bundled with the notebook. Download `winequality-red.csv` from [UCI](https://archive.ics.uci.edu/dataset/186/wine+quality) or Kaggle and place it next to the notebook.

---

## 🔬 Exploratory Data Analysis

Before modelling, the notebook examines the data from several angles.

### 1️⃣ How is quality distributed?

<div align="center">
<img src="images/quality_distribution.png" alt="Distribution of wine quality scores" width="420"/>
</div>

Most wines are **average**: scores of **5 and 6** dominate, while very poor (3-4) and excellent (8) wines are rare. This imbalance matters a lot later (see [Limitations](#%EF%B8%8F-limitations)).

### 2️⃣ Which chemical properties move with quality?

<div align="center">
<img src="assets/correlations.svg" alt="Feature correlation with quality" width="100%"/>
</div>

**What the numbers say** (taken from the notebook's correlation heatmap):

- 🟢 **Alcohol (+0.48)** is the strongest positive signal: stronger wines tend to be rated higher.
- 🟢 **Sulphates (+0.25)** and **citric acid (+0.23)** also help.
- 🔴 **Volatile acidity (−0.39)** is the strongest negative signal: the vinegar-like note hurts quality.
- ⚪ **Residual sugar (+0.01)** and **pH (−0.06)** barely correlate with quality on their own.

<div align="center">
<img src="images/correlation_heatmap.png" alt="Correlation heatmap" width="620"/>
<br/><sub><i>Full correlation heatmap from the notebook. It also reveals strongly related features, e.g. fixed acidity ↔ pH (−0.68) and free ↔ total SO₂ (+0.67).</i></sub>
</div>

### 3️⃣ Feature vs. quality bar plots

<details>
<summary><b>🖼️ Click to open the gallery of all 11 feature plots</b></summary>

<br/>

<div align="center">

| | | |
|:-:|:-:|:-:|
| <img src="images/fixed_acidity_vs_quality.png" width="230"/> | <img src="images/volatile_acidity_vs_quality.png" width="230"/> | <img src="images/citric_acid_vs_quality.png" width="230"/> |
| <img src="images/residual_sugar_vs_quality.png" width="230"/> | <img src="images/chlorides_vs_quality.png" width="230"/> | <img src="images/free_sulfur_dioxide_vs_quality.png" width="230"/> |
| <img src="images/total_sulfur_dioxide_vs_quality.png" width="230"/> | <img src="images/density_vs_quality.png" width="230"/> | <img src="images/pH_vs_quality.png" width="230"/> |
| <img src="images/sulphates_vs_quality.png" width="230"/> | <img src="images/alcohol_vs_quality.png" width="230"/> | |

</div>

</details>

---

## 🧠 Model & Methodology

### Step 1: Turn quality into a Good / Bad label

The original score runs from 3 to 8, but the project simplifies this into a **binary classification** problem:

<div align="center">
<img src="assets/class_balance.svg" alt="Label binarization" width="100%"/>
</div>

```python
Y = wine_dataset['quality'].apply(lambda y: 1 if y >= 7 else 0)
```

| Label | Meaning | Rule |
|:-:|---|---|
| `1` | 🍷 **Good** wine | quality ≥ 7 |
| `0` | 🥴 **Bad** wine | quality ≤ 6 |

### Step 2: Split the data

```python
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
```

| Set | Samples | Share |
|---|:-:|:-:|
| 🏋️ Training | **1,279** | 80% |
| 🧪 Testing | **320** | 20% |

### Step 3: Train a Random Forest

```python
model = RandomForestClassifier()
model.fit(X_train, Y_train)
```

A **Random Forest** builds many decision trees on random slices of the data and lets them **vote**. It copes well with non-linear patterns and mixed feature scales, so no feature scaling was needed. This run uses scikit-learn's **default hyperparameters**.

---

## 🏆 Results

<div align="center">
<img src="assets/results.svg" alt="Accuracy results" width="100%"/>
</div>

| Metric | Score |
|---|:-:|
| 🏋️ Training accuracy | **1.0000** (100%) |
| 🧪 Test accuracy | **0.9281** (92.8%) |

**How to read this honestly:**

- ✅ **92.8% on unseen data** is a good first result for a quick baseline.
- ⚠️ The wines are heavily skewed towards "Bad" (roughly 86% of the dataset), so a lazy model that *always* says "Bad" would already score about **86%**. The real improvement is therefore smaller than the headline number suggests. See [Limitations](#%EF%B8%8F-limitations).
- ⚠️ The gap between **100% train** and **92.8% test** is a classic sign of the forest **memorising** the training data (overfitting).

### 🔮 Predicting a brand-new wine

The notebook ends by classifying a single wine from its 11 measurements:

<div align="center">
<img src="assets/flow_predict.svg" alt="Prediction flow" width="100%"/>
</div>

```python
input_data = (7.3, 0.65, 0.0, 1.2, 0.065, 15.0, 21.0, 0.9946, 3.39, 0.47, 10.0)

input_data = np.asarray(input_data).reshape(1, -1)
prediction = model.predict(input_data)

print('Good Quality Wine' if prediction[0] == 1 else 'Bad Quality Wine')
# -> Good Quality Wine
```

> The input order must match the columns: `fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol`.

---

## 🗂️ Project Structure

```
📦 wine-quality-prediction
 ┣ 📓 Wine_Quality_Prediction.ipynb   # Full analysis & model
 ┣ 📄 winequality-red.csv             # Dataset (download separately)
 ┣ 📂 assets/                         # SVG graphics used in this README
 ┣ 📂 images/                         # Plots exported from the notebook
 ┗ 📘 README.md
```

---

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/wine-quality-prediction.git
cd wine-quality-prediction
```

### 2. Install the dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 3. Add the dataset

Download `winequality-red.csv` and place it in the project folder.

### 4. Fix the file path

The notebook was written in **Google Colab** and loads the data from a Colab path. Change this line to match your setup:

```python
# Original (Google Colab)
wine_dataset = pd.read_csv('/content/winequality-red.csv')

# Local machine
wine_dataset = pd.read_csv('winequality-red.csv')
```

### 5. Run it

```bash
jupyter notebook Wine_Quality_Prediction.ipynb
```

Or open it directly in Google Colab and upload the CSV.

---

## ⚠️ Limitations

Being upfront about what this project **does not** prove is part of doing good data science. These are the main caveats:

### 🎯 Evaluation

| Issue | Why it matters |
|---|---|
| **Accuracy alone is misleading** | With about 86% of wines labelled "Bad", a model that never predicts "Good" scores ≈86%. Accuracy hides how well the model finds the rare *good* wines. |
| **No precision, recall, F1 or confusion matrix** | We can't tell how many good wines are missed or how many bad wines are wrongly praised. |
| **Single train/test split** | One random split (`random_state=2`) can be lucky or unlucky. No cross-validation was used to confirm the score is stable. |
| **Small test set** | Only 320 wines are tested, and only a few dozen of them are "Good", so the estimate is noisy. |

### 🤖 Model

| Issue | Why it matters |
|---|---|
| **Overfitting** | 100% train vs 92.8% test accuracy shows the model memorises the training set. |
| **Default hyperparameters** | No tuning of tree depth, number of trees, etc. |
| **Not fully reproducible** | `RandomForestClassifier()` has no `random_state`, so re-running the notebook gives slightly different accuracy. |
| **Non-stratified split** | The Good/Bad ratio in train and test may differ slightly from the full dataset. |
| **Single algorithm** | Random Forest is never compared against other models, so we can't say it is the best choice. |

### 🍇 Data

| Issue | Why it matters |
|---|---|
| **Class imbalance** | Very few wines score 7 or 8 (and almost none score 3 or 8), so "Good" is under-represented. |
| **Binarization loses information** | A wine scoring 6 and one scoring 3 are both "Bad"; a 7 is "Good" but a 6 is not, even though they are nearly identical. The threshold is a judgment call. |
| **Red wine only** | The model says nothing about white wines or other varieties, regions or vintages. |
| **Subjective labels** | Quality scores come from human tasters and are inherently noisy. |
| **Possible duplicate rows** | This dataset is known to contain repeated samples. The notebook doesn't check for them, and duplicates landing in both train and test sets can inflate accuracy. |
| **Correlated features** | Several features move together (e.g. fixed acidity, pH, density, citric acid), and the notebook does not examine the effect. |
| **No outlier handling** | Extreme chloride, sulfur dioxide and sulphate values are left as they are. |

### 🛠️ Engineering

- The data path is **hard-coded for Google Colab**, so it breaks on other machines without editing.
- The model is **not saved**, so it must be retrained each time.
- There is **no interface or API**; predictions require editing the notebook.
- The final prediction triggers a harmless scikit-learn warning because the model was trained on a DataFrame but predicts on a NumPy array (no feature names).

---

## 🚀 Future Scope

<div align="center">

| 🌱 Quick wins | 🌿 Model upgrades | 🌳 Deployment & beyond |
|---|---|---|
| Add `random_state` to the model for reproducibility | Hyperparameter tuning with `GridSearchCV` / `RandomizedSearchCV` | Save the model with `joblib` |
| Use `stratify=Y` in `train_test_split` | Compare with Logistic Regression, SVM, Gradient Boosting, **XGBoost**, **LightGBM** | Build a **Streamlit** or **Flask** web app where users slide in values |
| Report precision, recall, F1, ROC-AUC and a **confusion matrix** | Handle imbalance with `class_weight='balanced'`, **SMOTE** or threshold tuning | Containerize with **Docker** and deploy to the cloud |
| Add **k-fold cross-validation** | Try **regression** or **multi-class** instead of binary labels | Add experiment tracking with **MLflow** |
| Check and remove duplicate rows | Reduce overfitting by limiting `max_depth` and increasing `min_samples_leaf` | Add unit tests and a CI pipeline |
| Plot **feature importance** | Explain predictions with **SHAP** or **LIME** | Extend to **white wine** and combined datasets |
| Make the data path configurable | Feature engineering (acidity ratios, free/total SO₂ ratio) | Add a model card documenting intended use |

</div>

### 🗺️ Roadmap

- [x] Load and inspect the data
- [x] Exploratory analysis and visualizations
- [x] Binary label creation
- [x] Random Forest baseline (92.8% test accuracy)
- [x] Single-wine prediction
- [ ] Richer evaluation metrics and cross-validation
- [ ] Hyperparameter tuning and model comparison
- [ ] Feature importance and explainability
- [ ] Web app for interactive predictions

---

## 🤝 Contributing

Contributions, ideas and suggestions are welcome!

1. 🍴 Fork the repository
2. 🌿 Create a branch: `git checkout -b feature/amazing-idea`
3. 💾 Commit your changes: `git commit -m "Add amazing idea"`
4. 📤 Push the branch: `git push origin feature/amazing-idea`
5. 🔃 Open a Pull Request

---

## 📚 Acknowledgements

- **Dataset:** P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 2009. Available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality).
- **Libraries:** [scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org), [Matplotlib](https://matplotlib.org) and [Seaborn](https://seaborn.pydata.org).

---

<div align="center">

### 🍷 If you found this project useful, please give it a ⭐

*Made with 🍇 and Python*

</div>
