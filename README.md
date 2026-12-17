<div align="center">

<img src="assets/banner.svg" alt="Wine Quality Prediction banner" width="100%"/>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random_Forest-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-data-150458?logo=pandas&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-plots-4C72B0)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test_accuracy-92.8%25-06D6A0)

### 🍷 Can a handful of lab measurements tell us whether a wine is good?

**A machine-learning project that predicts whether a red wine is Good or Bad from its physicochemical properties, using a Random Forest classifier.**

[📖 Overview](#-overview) • [📊 Dataset](#-dataset) • [🔬 Insights](#-exploratory-data-analysis) • [🧠 Model](#-model--methodology) • [🏆 Results](#-results) • [🚧 Limitations](#-limitations) • [🔭 Future Scope](#-future-scope)

</div>

---

## 📖 Overview

Wine experts judge quality by taste, smell and experience, which is slow, subjective and expensive. This project asks a simple question: **can the chemistry of a wine alone predict its quality?**

Using the classic **Red Wine Quality** dataset (1,599 wines, 11 chemical measurements each), the notebook walks through a complete, beginner-friendly machine-learning workflow:

- 🔍 **Explore** the data with statistics, count plots, bar plots and a correlation heatmap
- 🏷️ **Convert** the 0-10 quality score into a simple Good / Bad label
- ✂️ **Split** the data into training and testing sets
- 🌲 **Train** a Random Forest classifier
- 🎯 **Evaluate** it with accuracy, then use it on a brand-new wine

<p align="center">
  <img src="assets/pipeline.svg" alt="Project pipeline" width="100%"/>
</p>

## 📊 Dataset

The notebook uses `winequality-red.csv`, the red-wine subset of the well-known **Wine Quality** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality) (Cortez et al., 2009), also available on Kaggle.

| Property | Value |
|---|---|
| 📐 Shape | 1,599 rows × 12 columns |
| 🕳️ Missing values | None (verified with `isnull().sum()`) |
| 🎯 Target | `quality`, a score from 3 to 8 in this data (mean ≈ 5.64) |
| 🔢 Features | 11 numeric physicochemical measurements |

<details>
<summary>🧬 <b>Click to see all 11 features</b></summary>

| Feature | What it measures |
|---|---|
| `fixed acidity` | Non-volatile acids (such as tartaric acid) |
| `volatile acidity` | Acetic acid; too much gives a vinegar taste |
| `citric acid` | Adds freshness and flavour |
| `residual sugar` | Sugar left after fermentation |
| `chlorides` | Salt content |
| `free sulfur dioxide` | Free SO₂, a preservative |
| `total sulfur dioxide` | Free plus bound SO₂ |
| `density` | Density of the wine |
| `pH` | Acidity level |
| `sulphates` | Wine additive that acts as a preservative |
| `alcohol` | Alcohol percentage |

</details>

> 📥 **Note:** the dataset file is not bundled with the notebook. Download `winequality-red.csv` from UCI or Kaggle and place it next to the notebook.

## 🔬 Exploratory Data Analysis

Before modelling, the notebook examines the data from several angles.

### 1️⃣ How is quality distributed?

<p align="center">
  <img src="assets/quality_distribution.svg" alt="Distribution of wine quality scores" width="100%"/>
</p>

Most wines are average: scores of **5 and 6 dominate**, while very poor (3-4) and excellent (8) wines are rare. This imbalance matters a lot later (see [Limitations](#-limitations)).

### 2️⃣ Which chemical properties move with quality?

<p align="center">
  <img src="assets/feature_correlation.svg" alt="Feature correlation with quality" width="100%"/>
</p>

What the numbers say:

- 🟢 **Alcohol (+0.48)** is the strongest positive signal: stronger wines tend to be rated higher.
- 🟢 **Sulphates (+0.25)** and **citric acid (+0.23)** also help.
- 🔴 **Volatile acidity (−0.39)** is the strongest negative signal: the vinegar-like note hurts quality.
- ⚪ **Residual sugar (+0.01)** and **pH (−0.06)** barely correlate with quality on their own.

<p align="center">
  <img src="images/correlation_heatmap.png" alt="Correlation heatmap" width="70%"/>
  <br/><sub>Full correlation heatmap from the notebook. It also reveals strongly related features, e.g. fixed acidity ↔ pH (−0.68) and free ↔ total SO₂ (+0.67).</sub>
</p>

### 3️⃣ Feature vs. quality bar plots

<details>
<summary>🖼️ <b>Click to open the gallery of all 11 feature plots</b></summary>

<p align="center">
  <img src="images/bar_fixed_acidity.png" alt="Fixed acidity vs quality" width="32%"/>
  <img src="images/bar_volatile_acidity.png" alt="Volatile acidity vs quality" width="32%"/>
  <img src="images/bar_citric_acid.png" alt="Citric acid vs quality" width="32%"/>
  <img src="images/bar_residual_sugar.png" alt="Residual sugar vs quality" width="32%"/>
  <img src="images/bar_chlorides.png" alt="Chlorides vs quality" width="32%"/>
  <img src="images/bar_free_sulfur_dioxide.png" alt="Free sulfur dioxide vs quality" width="32%"/>
  <img src="images/bar_total_sulfur_dioxide.png" alt="Total sulfur dioxide vs quality" width="32%"/>
  <img src="images/bar_density.png" alt="Density vs quality" width="32%"/>
  <img src="images/bar_pH.png" alt="pH vs quality" width="32%"/>
  <img src="images/bar_sulphates.png" alt="Sulphates vs quality" width="32%"/>
  <img src="images/bar_alcohol.png" alt="Alcohol vs quality" width="32%"/>
</p>

</details>

## 🧠 Model & Methodology

### Step 1: Turn quality into a Good / Bad label

The original score runs from 3 to 8, but the project simplifies this into a **binary classification** problem:

<p align="center">
  <img src="assets/label_binarization.svg" alt="Label binarization" width="100%"/>
</p>

```python
Y = wine_dataset['quality'].apply(lambda y: 1 if y >= 7 else 0)
```

| Label | Meaning | Rule |
|:---:|---|---|
| `1` | 🍷 Good wine | quality ≥ 7 |
| `0` | 🥴 Bad wine | quality ≤ 6 |

### Step 2: Split the data

```python
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
```

| Set | Samples | Share |
|---|:---:|:---:|
| 🏋️ Training | 1,279 | 80% |
| 🧪 Testing | 320 | 20% |

### Step 3: Train a Random Forest

```python
model = RandomForestClassifier()
model.fit(X_train, Y_train)
```

A Random Forest builds many decision trees on random slices of the data and lets them vote. It copes well with non-linear patterns and mixed feature scales, so no feature scaling was needed. This run uses scikit-learn's default hyperparameters.

## 🏆 Results

<p align="center">
  <img src="assets/results.svg" alt="Accuracy results" width="100%"/>
</p>

| Metric | Score |
|---|:---:|
| 🏋️ Training accuracy | **1.0000** (100%) |
| 🧪 Test accuracy | **0.9281** (92.8%) |

> 💡 Only about **14%** of the wines are rated "Good", so always guessing "Bad" would already score around **86%**. The 92.8% is a solid result, but it should be read with that in mind.

### 🔮 Predicting a brand-new wine

The notebook ends by classifying a single wine from its 11 measurements:

<p align="center">
  <img src="assets/prediction_flow.svg" alt="Prediction flow" width="100%"/>
</p>

```python
input_data = (7.3, 0.65, 0.0, 1.2, 0.065, 15.0, 21.0, 0.9946, 3.39, 0.47, 10.0)

input_data = np.asarray(input_data).reshape(1, -1)
prediction = model.predict(input_data)

print('Good Quality Wine' if prediction[0] == 1 else 'Bad Quality Wine')
# -> Good Quality Wine
```

The input order must match the columns: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol.

## 📁 Project Structure

```
📦 wine-quality-prediction
 ┣ 📓 Wine_Quality_Prediction.ipynb   # Full analysis & model
 ┣ 📄 winequality-red.csv             # Dataset (download separately)
 ┣ 📂 assets/                         # SVG graphics used in this README
 ┣ 📂 images/                         # Plots exported from the notebook
 ┗ 📘 README.md
```

## 🔧 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/wine-quality-prediction.git
cd wine-quality-prediction
```

**2. Install the dependencies**

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

**3. Add the dataset**

Download `winequality-red.csv` and place it in the project folder.

**4. Fix the file path**

The notebook was written in Google Colab and loads the data from a Colab path. Change this line to match your setup:

```python
# Original (Google Colab)
wine_dataset = pd.read_csv('/content/winequality-red.csv')

# Local machine
wine_dataset = pd.read_csv('winequality-red.csv')
```

**5. Run it**

```bash
jupyter notebook Wine_Quality_Prediction.ipynb
```

Or open it directly in Google Colab and upload the CSV.

## 🚧 Limitations

- **Accuracy alone is not the full picture.** Most wines in the data are "Bad", so the model is tested mostly on the common class. Precision, recall and a confusion matrix would show how well it finds the good wines.
- **The model fits the training data very closely** (100% train vs 92.8% test), and it was tested on a single split without cross-validation or tuning.
- **Limited data.** It covers red wine only, with about 1,600 samples and few examples of very high or very low scores. Results may not carry over to other wines.
- **Quality ratings are subjective**, and turning them into Good / Bad (score of 7 or more) is a simplification.

## 🔭 Future Scope

- Add precision, recall, F1 and cross-validation for a fuller evaluation.
- Tune the model and compare it with other algorithms.
- Show which features matter most, and extend the project to white wine.
- Wrap the model in a small web app so anyone can try it.

## 📚 Acknowledgements

- **Dataset:** P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 2009. Available from the UCI Machine Learning Repository.
- **Libraries:** scikit-learn, pandas, NumPy, Matplotlib and Seaborn.

<div align="center">

🍷 If you found this project useful, please give it a ⭐

</div>
