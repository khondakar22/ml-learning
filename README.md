<div align="center">

# 🧠 ml-learning

**A hands-on tour through classical machine learning — one folder per technique, each with runnable code and the data it learns from.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)](https://keras.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=flat-square)](https://xgboost.readthedocs.io/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)

</div>

---

## About

This repository is my working lab for machine learning. Rather than a single
sprawling notebook, each technique lives in its own folder beside the dataset it
operates on, so any script can be opened and run in isolation — no hidden
cell-execution order, no missing state.

Most scripts follow the same shape: load → preprocess → fit → evaluate → report.
They print their metrics to stdout and, where it helps, render a plot.

---

## Table of Contents

- [Repository Map](#repository-map)
- [Supervised Classification](#-supervised-classification)
- [Model Comparison](#-model-comparison)
- [Clustering](#-clustering)
- [Dimensionality Reduction](#-dimensionality-reduction)
- [Association Rule Learning](#-association-rule-learning)
- [Reinforcement Learning](#-reinforcement-learning)
- [Natural Language Processing](#-natural-language-processing)
- [Deep Learning](#-deep-learning)
- [Data Auditing Pipeline](#-data-auditing-pipeline)
- [Getting Started](#getting-started)
- [A Note on Data](#a-note-on-data)

---

## Repository Map

| Domain | Folder | Dataset | Techniques |
| :--- | :--- | :--- | :--- |
| Classification | *(root)* | `Social_Network_Ads.csv` | Decision Tree, Random Forest, Naive Bayes, Kernel SVM |
| Model comparison | [`Classification_Optimization/`](Classification_Optimization/) | `Data.csv` (breast cancer) | 7 classifiers + XGBoost, head-to-head |
| Clustering | [`Clustering/`](Clustering/) | `Mall_Customers.csv` | K-Means, Hierarchical |
| Dimensionality reduction | [`Dimensionality_Reduction/`](Dimensionality_Reduction/) | `Wine.csv` | PCA, Kernel PCA, LDA |
| Association rules | [`Apriori/`](Apriori/) · [`Eclat/`](Eclat/) | `Market_Basket_Optimisation.csv` | Apriori, Eclat |
| Reinforcement learning | [`Reinforcement_Learning/`](Reinforcement_Learning/) | `Ads_CTR_Optimisation.csv` | UCB, Thompson Sampling |
| NLP | [`NLP/`](NLP/) | `Restaurant_Reviews.tsv` | Bag of Words + classifier |
| Deep learning (tabular) | [`Artificial_Neural_Network/`](Artificial_Neural_Network/) | `Churn_Modelling.csv` | Keras ANN |
| Deep learning (vision) | [`CNN/`](CNN/) | Dogs vs. Cats images | Convolutional network |
| Data engineering | [`Anomoly_Detection/`](Anomoly_Detection/) · [`test_review/`](test_review/) | `reviews.csv` | Validation & anomaly rules |

---

## 📊 Supervised Classification

Four classifiers applied to the same social-network ad dataset, which makes the
decision boundaries directly comparable.

| Script | Algorithm |
| :--- | :--- |
| [`Decision_Tree_Classification.py`](Decision_Tree_Classification.py) | Decision tree |
| [`Random_Forest_Tree.py`](Random_Forest_Tree.py) | Random forest ensemble |
| [`Naive_Bayes.py`](Naive_Bayes.py) | Gaussian Naive Bayes |
| [`Kernal_SVM.py`](Kernal_SVM.py) | Support vector machine, RBF kernel |

```bash
python3 Decision_Tree_Classification.py
```

---

## 🏁 Model Comparison

[`Classification_Optimization/`](Classification_Optimization/) runs the whole
classifier family against one breast-cancer dataset so accuracy can be weighed
on identical splits.

```
Breast_Logistic_Regression.py     Breast_Naive_Bayes.py
Breast_K_Nearest.py               Breast_Decision_Tree.py
Breast_Support_Vector_Machine.py  Breast_Random_Forest_Tree.py
Breast_Kernal_SVM.py              X_G_Boost.py          ← gradient boosting
```

---

## 🧩 Clustering

Customer segmentation on mall shopper data, solved two ways:

- **K-Means** — [`Mail_Customer_K_Means.py`](Clustering/K_Means_Clustering/Mail_Customer_K_Means.py), with the elbow method to pick *k*
- **Hierarchical** — [`Mail_Customer_Hierarchical_Clustering.py`](Clustering/Hierarchy_Clustering/Mail_Customer_Hierarchical_Clustering.py), with a dendrogram to justify the cut

---

## 📉 Dimensionality Reduction

Three projection methods on the same `Wine.csv` dataset, so the difference
between unsupervised and supervised reduction is visible side by side.

| Folder | Method | Nature |
| :--- | :--- | :--- |
| `PCA/` | Principal Component Analysis | Unsupervised, linear |
| `Kernal_PCA/` | Kernel PCA | Unsupervised, non-linear |
| `Linear_Discriminant_Analysis/` | LDA | Supervised |

---

## 🛒 Association Rule Learning

Market-basket mining over the same transaction log, contrasting the two
classic algorithms:

- [`Apriori/`](Apriori/) — breadth-first candidate generation, yields support/confidence/lift
- [`Eclat/`](Eclat/) — vertical intersection, support only, considerably simpler

---

## 🎰 Reinforcement Learning

The multi-armed bandit problem — choosing which ad to serve to maximise
click-through — approached from both angles:

- [`Upper_Confidence_Bound/`](Reinforcement_Learning/Upper_Confidence_Bound/) — deterministic, confidence-interval driven
- [`Thompson_Sampling/`](Reinforcement_Learning/Thompson_Sampling/) — probabilistic, Bayesian posterior sampling

---

## 💬 Natural Language Processing

[`NLP/Bag_Of_Words.py`](NLP/Bag_Of_Words.py) — sentiment classification on 1,000
restaurant reviews. Covers the full text pipeline: cleaning, stemming,
stop-word removal, vectorisation, then classification.

> On first run the script downloads NLTK's stop-word corpus to the standard
> NLTK data directory; later runs detect it and skip the download.

---

## 🤖 Deep Learning

### Tabular — Customer Churn
[`Artificial_Neural_Network/`](Artificial_Neural_Network/)

A Keras ANN predicting bank-customer churn. The trained model and the **fitted**
preprocessing objects are committed, so inference needs no retraining:

```
churn_model.h5        trained network
scaler.pkl            feature scaler
label_encoder.pkl     gender encoding
onehot_encoder.pkl    geography encoding
```

| Script | Purpose |
| :--- | :--- |
| `ANN_Sophisticated_Gradient.py` | Train the network |
| `ANN_Model_Testing.py` | Score a new customer against the saved model |

### Vision — Dogs vs. Cats
[`CNN/`](CNN/)

A convolutional network for binary image classification. Trained weights are
committed in both formats (`predict_dog_cat_model.keras`, `.h5`), so prediction
works out of the box:

```bash
python3 CNN/Use_Dog_Cat_Model.py
```

**The training images are not in this repository.** `CNN/dataset/` is roughly
237 MB across 10,000 JPEGs and is deliberately gitignored. To retrain with
`Convolutional_neural_network.py`, fetch the Dogs vs. Cats dataset and recreate:

```
CNN/dataset/
├── training_set/
│   ├── cats/
│   └── dogs/
├── test_set/
│   ├── cats/
│   └── dogs/
└── single_prediction/
```

---

## 🔍 Data Auditing Pipeline

Not a model — a data-integrity engine, and the most engineered code here.

[`Anomoly_Detection/`](Anomoly_Detection/) ingests an academic peer-review CSV
and runs it through four strictly separated phases:

```
Ingestion  →  Statistics  →  Anomaly Detection  →  Export
```

Design notes worth calling out:

- **Strict schema validation** against a 14-column contract, with true physical
  line numbers preserved through parsing so every error is traceable to source.
- **Two interchangeable ingestion modes** behind one flag: fast positional
  `csv.reader` parsing, or key-based `csv.DictReader` that is immune to
  reordered columns.
- **Memory-conscious DTOs** using `__slots__`, dropping heavy free-text fields
  during ingestion since no downstream phase reads them.
- **Logical anomaly rules**, such as detecting a recommendation that contradicts
  its own overall-score band (a *Strong Accept* scored 3.2, for instance).

```bash
cd Anomoly_Detection
python3 solution.py reviews.csv      # → results.json
```

[`test_review/`](test_review/) is an independent attempt at the same problem,
kept for comparison — a NumPy-leaning three-stage variant.

---

## Getting Started

```bash
# Clone
git clone https://github.com/khondakar22/ml-learning.git
cd ml-learning

# Isolate
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install
pip install numpy pandas scipy matplotlib seaborn \
            scikit-learn xgboost apyori nltk \
            tensorflow keras
```

Then run any script directly:

```bash
python3 Naive_Bayes.py
```

Deep-learning dependencies (`tensorflow`, `keras`) are only needed for
[`Artificial_Neural_Network/`](Artificial_Neural_Network/), [`CNN/`](CNN/), and
`Dimensionality_Reduction/Kernal_PCA/`. Everything else runs on the
scikit-learn stack alone.

---

## A Note on Data

The datasets committed here are small, public teaching sets, kept alongside
their scripts so each example is self-contained and reproducible.

Two things are intentionally excluded:

| Excluded | Size | Why |
| :--- | :--- | :--- |
| `.venv/` | ~170 MB | Environment, not source — rebuild it from the install command above |
| `CNN/dataset/` | ~237 MB | 10,000 binary images don't belong in git history |

---

<div align="center">

**Khondakar Readul Islam** · [@khondakar22](https://github.com/khondakar22)

</div>
