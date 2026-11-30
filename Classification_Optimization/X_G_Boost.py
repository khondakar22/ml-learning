import multiprocessing
# The following line is often used on macOS/Linux to prevent issues with some libraries
# when they use multiprocessing. It might not be strictly necessary but generally doesn't hurt.
try:
    multiprocessing.set_start_method('fork', force=True)
except RuntimeError:
    # This can happen if the start method has already been set,
    # or if 'fork' is not available (e.g., on Windows where 'spawn' is default)
    # For Windows, XGBoost generally works well with the default 'spawn'.
    print("Note: multiprocessing.set_start_method('fork') could not be applied.")
    pass

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder # Import LabelEncoder
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, roc_curve, auc, precision_recall_curve
import seaborn as sns
from xgboost import XGBClassifier # Moved import to top with others
from sklearn.model_selection import learning_curve
import os

# Setting the style for seaborn
sns.set_theme(style="whitegrid")

print("Current Working Directory:", os.getcwd())

# --- 1. Importing the dataset ---
dataset = pd.read_csv('Data.csv') # Assuming 'Data.csv' is your dataset
X = dataset.iloc[:, :-1].values
y_original = dataset.iloc[:, -1].values # Keep original y for reference if needed

print(f"Original unique labels in y: {np.unique(y_original)}") # e.g., should show [2 4] or similar

# --- 2. Encode Target Variable y ---
# Convert labels (e.g., 2 and 4) to 0 and 1 for XGBoost
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_original) # y will now contain 0s and 1s

print(f"Encoded unique labels in y: {np.unique(y)}") # Should show [0 1]
# To see the original classes corresponding to 0 and 1:
# print(f"LabelEncoder classes: {label_encoder.classes_}")
# For example, if original was [2, 4], label_encoder.classes_ would be [2, 4]
# meaning 0 maps to 2, and 1 maps to 4. Or, if original was ['Milligant', 'Tuberculosis']
# it would map them alphabetically e.g. 'Milligant' to 0 and 'Tuberculosis' to 1.
# Let's assume numeric labels 2 and 4 for now, where 2 becomes 0 and 4 becomes 1.
# If 2 = 'Milligant' and 4 = 'Tuberculosis', then 0 = 'Milligant', 1 = 'Tuberculosis'

# Define class names based on the encoding.
# IMPORTANT: Verify this order. If original label 2 maps to 'Milligant' and 4 to 'Tuberculosis',
# and LabelEncoder maps 2->0 and 4->1, then class_names should be ['Milligant', 'Tuberculosis']
# to correspond to labels 0 and 1 respectively.
# If your original labels in 'Data.csv' for 'Milligant' is numerically smaller than for 'Tuberculosis'
# this order should be correct.
class_names = ['Milligant', 'Tuberculosis'] # Assuming 0 maps to Milligant, 1 to Tuberculosis

# --- 3. Splitting the dataset into the Training set and Test set ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0) # Use encoded y

# --- 4. Feature Scaling ---
# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)

# --- 5. Training XGBoost model on the Training set ---
# use_label_encoder=False is fine (and default in newer versions).
# eval_metric='mlogloss' is typically for when predict_proba is used.
# For binary classification, 'logloss' or 'error' are also common.
# classifier = XGBClassifier()
# classifier.fit(X_train, y_train) # y_train now has 0s and 1s

# --- 6. Predicting the Test set results ---
# y_pred = classifier.predict(X_test) # y_pred will also be 0s and 1s

# Display the predicted values
# print("Predicted values vs Actual values (encoded):\n", np.concatenate((y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), axis=1))

# --- 7. Making the Confusion Matrix ---
# cm = confusion_matrix(y_test, y_pred)
# plt.figure(figsize=(8, 6)) # Adjusted size
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
#             xticklabels=class_names, yticklabels=class_names)
# plt.title('Confusion Matrix')
# plt.xlabel('Predicted')
# plt.ylabel('Actual')
# The xticks/yticks below were a bit off for heatmap direct labeling, using xticklabels above is better.
# plt.xticks(ticks=[0.5, 1.5], labels=class_names) # Adjusted based on 0 and 1
# plt.yticks(ticks=[0.5, 1.5], labels=class_names) # Adjusted based on 0 and 1
# plt.show()
# plt.close()

# --- 8. Displaying the accuracy score ---
# accuracy = accuracy_score(y_test, y_pred)
# print(f'Accuracy: {accuracy * 100:.2f}%')
# (Optional: Plotting accuracy as text - consider removing if not essential for clarity)

# --- 9. Displaying the classification report ---
# report = classification_report(y_test, y_pred, target_names=class_names)
# print("Classification Report:\n", report)

# Applying K-Fold Cross Validation
# from sklearn.model_selection import cross_val_score
# accuracies = cross_val_score(estimator=classifier, X=X_train, y=y_train, cv=10)
# print(f'Cross-Validation Accuracy: {accuracies.mean() * 100:.2f}% (+/- {accuracies.std() * 100:.2f}%)')
# Grid Search for Hyperparameter Tuning

from sklearn.model_selection import GridSearchCV

# Define parameter grid (example, expand this)
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 4, 5, 6],
    # Add other parameters like 'subsample', 'colsample_bytree', etc.
}

# Use your existing X_train, y_train (scaled X_train)
grid_search = GridSearchCV(estimator=XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=0),
                           param_grid=param_grid,
                           scoring='accuracy',
                           cv=5, # 5-fold cross-validation
                           verbose=1,
                           n_jobs=-1) # Use all available cores

grid_search.fit(X_train, y_train)
print(f"Best parameters found: {grid_search.best_params_}")
print(f"Best cross-validation accuracy: {grid_search.best_score_ * 100:.2f}%")

# Use the best estimator for predictions
# best_classifier = grid_search.best_estimator_
# y_pred = best_classifier.predict(X_test)
# ... re-evaluate accuracy on test set ...

print("\n--- Evaluating the tuned model on the test set ---")

# Option A: Use the best_estimator_ directly from GridSearchCV
best_classifier = grid_search.best_estimator_

# (If you wanted to do it manually - Option B, just for understanding)
# This is what grid_search.best_estimator_ essentially is:
best_params = grid_search.best_params_
manual_best_classifier = XGBClassifier(
    learning_rate=best_params['learning_rate'],
    max_depth=best_params['max_depth'],
    n_estimators=best_params['n_estimators'],
    use_label_encoder=False, # Keep consistent with your GridSearchCV estimator
    eval_metric='logloss',   # Keep consistent
    random_state=0           # Keep consistent
)
manual_best_classifier.fit(X_train, y_train)
best_classifier = manual_best_classifier # then use this

# Now, use 'best_classifier' to make predictions on the test set
y_pred_tuned = best_classifier.predict(X_test)

# Display the predicted values
print("Predicted values vs Actual values (encoded):\n", np.concatenate((y_pred_tuned.reshape(len(y_pred_tuned), 1), y_test.reshape(len(y_test), 1)), axis=1))

# --- 7. Making the Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred_tuned)
plt.figure(figsize=(8, 6)) # Adjusted size
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
# The xticks/yticks below were a bit off for heatmap direct labeling, using xticklabels above is better.
plt.xticks(ticks=[0.5, 1.5], labels=class_names) # Adjusted based on 0 and 1
plt.yticks(ticks=[0.5, 1.5], labels=class_names) # Adjusted based on 0 and 1
plt.show()
plt.close()

# --- 8. Displaying the accuracy score ---
accuracy = accuracy_score(y_test, y_pred_tuned)
print(f'Accuracy: {accuracy * 100:.2f}%')
# (Optional: Plotting accuracy as text - consider removing if not essential for clarity)

# --- 9. Displaying the classification report ---
report = classification_report(y_test, y_pred_tuned, target_names=class_names)
print("Classification Report:\n", report)

# (Optional: Displaying the classification report as a heatmap - advanced visualization)
# report_df = pd.DataFrame(classification_report(y_test, y_pred, target_names=class_names, output_dict=True)).transpose()
# plt.figure(figsize=(8, 5)) # Adjusted
# sns.heatmap(report_df.iloc[:-3, :-1], annot=True, cmap='Blues', fmt=".2f") # Plotting precision, recall, f1
# plt.title('Classification Report Metrics')
# plt.show()
# plt.close()

# --- 10. ROC Curve ---
# y_test is already binary (0s and 1s) due to LabelEncoder
y_prob = best_classifier.predict_proba(X_test)[:, 1] # Probabilities for the positive class (label 1)
fpr, tpr, thresholds_roc = roc_curve(y_test, y_prob) # Use y_test directly
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6)) # Adjusted size
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='grey', lw=2, linestyle='--') # Diagonal line
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()
plt.close()

# --- 11. Precision-Recall Curve ---
# y_test is already binary (0s and 1s)
precision, recall, thresholds_pr = precision_recall_curve(y_test, y_prob) # Use y_test directly

plt.figure(figsize=(8, 6)) # Adjusted size
plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.ylim([0.0, 1.05])
plt.xlim([0.0, 1.0])
plt.title('Precision-Recall Curve')
plt.legend(loc='best')
plt.show()
plt.close()

# (Optional: Plotting metrics bar chart - can be verbose, ensure it's needed)

# (Optional: Normalized Confusion Matrix - good for imbalanced classes)
# cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
# plt.figure(figsize=(8, 6))
# sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', cbar=False,
#             xticklabels=class_names, yticklabels=class_names)
# plt.title('Normalized Confusion Matrix')
# plt.xlabel('Predicted')
# plt.ylabel('Actual')
# plt.show()
# plt.close()

# --- 12. Learning Curve ---
# Ensure classifier is defined (it is)
train_sizes, train_scores, test_scores = learning_curve(
    estimator=best_classifier, X=X_train, y=y_train, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10), scoring='accuracy' # Specify scoring
)
train_scores_mean = np.mean(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8, 6)) # Adjusted size
plt.plot(train_sizes, train_scores_mean, 'o-', color='blue', label='Training score')
plt.plot(train_sizes, test_scores_mean, 'o-', color='red', label='Cross-validation score')
plt.title('Learning Curve')
plt.xlabel('Training Examples')
plt.ylabel('Score (Accuracy)')
plt.legend(loc='best')
plt.grid(True)
plt.show()
plt.close()

# --- 13. Feature Importance ---
if hasattr(best_classifier, 'feature_importances_'):
    feature_importance = best_classifier.feature_importances_
    # Assuming your original DataFrame 'dataset' has column names
    # and X was created by dropping the last column.
    if isinstance(X, pd.DataFrame): # Should be dataset.iloc[:, :-1] which is a DataFrame initially
        features = dataset.columns[:-1]
    elif isinstance(dataset, pd.DataFrame) and X.shape[1] == len(dataset.columns[:-1]):
         features = dataset.columns[:-1]
    else:
        features = [f"Feature {i}" for i in range(X_train.shape[1])] # Generic feature names

    # Create a pandas Series for easier sorting and plotting
    importances_series = pd.Series(feature_importance, index=features)
    sorted_importances = importances_series.sort_values(ascending=True)

    plt.figure(figsize=(10, max(6, len(sorted_importances) * 0.3))) # Adjusted size
    sorted_importances.plot(kind='barh', color='skyblue')
    plt.xlabel('Importance')
    plt.ylabel('Features')
    plt.title('Feature Importance')
    plt.tight_layout()
    plt.show()
    plt.close()

print("Script finished.")