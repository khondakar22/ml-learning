# ml_learning

A working notebook-in-script-form of my machine learning practice: one folder per
technique, each with a runnable Python script and the dataset it trains on.
Most scripts are self-contained — run them top to bottom and they print metrics
and/or save a plot.

## Layout

### Classification (single-file, root level)
| File | Technique |
| --- | --- |
| `Decision_Tree_Classification.py` | Decision tree on `Social_Network_Ads.csv` |
| `Random_Forest_Tree.py` | Random forest ensemble |
| `Naive_Bayes.py` | Gaussian Naive Bayes |
| `Kernal_SVM.py` | SVM with an RBF kernel |

### `Classification_Optimization/`
The same family of classifiers run head-to-head on a breast-cancer dataset
(`Data.csv`), so the results are directly comparable: logistic regression, KNN,
SVM, kernel SVM, Naive Bayes, decision tree, random forest, plus `X_G_Boost.py`
for gradient boosting.

### `Clustering/`
K-means and hierarchical clustering on mall-customer segmentation data.

### `Dimensionality_Reduction/`
PCA, kernel PCA, and linear discriminant analysis, each applied to the `Wine.csv`
dataset so the projections can be compared.

### `Apriori/` and `Eclat/`
Association-rule mining over `Market_Basket_Optimisation.csv`.

### `Reinforcement_Learning/`
Upper Confidence Bound and Thompson Sampling solving the same ad click-through
bandit problem (`Ads_CTR_Optimisation.csv`).

### `NLP/`
`Bag_Of_Words.py` — sentiment classification on restaurant reviews.

### `Artificial_Neural_Network/`
Keras ANN for customer-churn prediction. Includes the trained model
(`churn_model.h5`) and the fitted preprocessing objects (`*.pkl`), so
`ANN_Model_Testing.py` can score new input without retraining.

### `CNN/`
Convolutional network for dog-vs-cat image classification. The trained weights
are committed (`predict_dog_cat_model.keras` / `.h5`) so `Use_Dog_Cat_Model.py`
runs immediately.

**The training images are not in this repo.** `CNN/dataset/` is ~237 MB of
JPEGs and is gitignored. To retrain with `Convolutional_neural_network.py`,
fetch the Dogs vs. Cats dataset and recreate this structure:

```
CNN/dataset/
├── training_set/{cats,dogs}/
├── test_set/{cats,dogs}/
└── single_prediction/
```

### `Anomoly_Detection/` and `test_review/`
Not a model — a data-auditing pipeline. It ingests an academic peer-review CSV,
validates it against a strict 14-column schema, computes summary statistics, and
flags logical anomalies (e.g. a recommendation that doesn't match its overall
score band). `Anomoly_Detection/` holds the iterations of my own solution;
`test_review/` is a separate take on the same problem.

```bash
cd Anomoly_Detection && python3 solution.py reviews.csv   # writes results.json
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn tensorflow xgboost apyori
```

The virtual environment itself is gitignored.
