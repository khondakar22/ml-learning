import multiprocessing
multiprocessing.set_start_method('fork', force=True)
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
from sklearn.metrics import classification_report, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import learning_curve

# Setting the style for seaborn
sns.set_theme(style="whitegrid")
import os
print("Current Working Directory:", os.getcwd())

# Importing the dataset
dataset = pd.read_csv('Data.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# Splitting the dataset into the Training set and Test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Fitting Decision Tree to the Training set
classifier = DecisionTreeClassifier(criterion='entropy', random_state=0)
classifier.fit(X_train, y_train)

# Predicting the Test set results
y_pred = classifier.predict(X_test)

# Display the predicted values
print("Predicted values:", np.concatenate((y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), axis=1))

# Making the Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Visualising the Confusion Matrix
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(ticks=[0.5, 1.5], labels=['Milligant', 'Tuberculosis'])
plt.yticks(ticks=[0.5, 1.5], labels=['Milligant', 'Tuberculosis'])
plt.show()
plt.close()

# Displaying the accuracy score
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
plt.figure(figsize=(10, 7))
plt.text(0.5, 0.5, f'Accuracy: {accuracy * 100:.2f}%', fontsize=20, ha='center', va='center')
plt.title('Accuracy Score')
plt.axis('off')
plt.show()
plt.close()

# Displaying the classification report
report = classification_report(y_test, y_pred)
print(report)

# Displaying the classification report as a heatmap
report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
plt.figure(figsize=(10, 7))
sns.heatmap(report_df.iloc[:-1, :].T, annot=True, cmap='Blues', cbar=False)
plt.title('Classification Report')
plt.xlabel('Metrics')
plt.ylabel('Classes')
plt.xticks(ticks=[0, 1], labels=['Milligant', 'Tuberculosis'])
plt.yticks(ticks=[0, 1], labels=['Milligant', 'Tuberculosis'])
plt.show()
plt.close()

# Map labels to {0, 1} or specify pos_label
y_test_binary = np.where(y_test == 4, 1, 0)  # Map 4 to 1 (positive) and 2 to 0 (negative)

# Calculate probabilities and ROC curve
y_prob = classifier.predict_proba(X_test)[:, 1]  # Use predict_proba for probabilities
fpr, tpr, thresholds = roc_curve(y_test_binary, y_prob)
roc_auc = auc(fpr, tpr)

# Plot the ROC curve
plt.figure(figsize=(10, 7))
plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='red', linestyle='--')  # Diagonal line
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()
plt.close()

# Calculate precision and recall
precision, recall, thresholds = precision_recall_curve(y_test_binary, y_prob)

# Plot the Precision-Recall curve
plt.figure(figsize=(10, 7))
plt.plot(recall, precision, color='blue', label='Precision-Recall curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.show()
plt.close()

# CAP Curve
# Sort probabilities and corresponding true labels
sorted_indices = np.argsort(y_prob)[::-1]  # Sort in descending order
y_sorted = y_test_binary[sorted_indices]

# Calculate cumulative positives
cumulative_positives = np.cumsum(y_sorted)
total_positives = np.sum(y_sorted)
total_instances = len(y_sorted)

# Create the CAP curve
plt.figure(figsize=(10, 7))
plt.plot(
    np.arange(1, total_instances + 1) / total_instances,  # Proportion of dataset
    cumulative_positives / total_positives,  # Proportion of positives
    label='Model CAP Curve', color='blue'
)

# Add the random model line
plt.plot(
    [0, 1], [0, 1], linestyle='--', color='red', label='Random Model'
)

# Add the perfect model line
plt.plot(
    [0, total_positives / total_instances, 1],
    [0, 1, 1],
    linestyle='--', color='green', label='Perfect Model'
)

# Add labels and legend
plt.title('Cumulative Accuracy Profile (CAP) Curve')
plt.xlabel('Proportion of Dataset')
plt.ylabel('Proportion of Positives')
plt.legend(loc='lower right')
plt.show()
plt.close()

# Normalize the confusion matrix
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

# Plot the normalized confusion matrix
plt.figure(figsize=(10, 7))
sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', cbar=False)
plt.title('Normalized Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(ticks=[0.5, 1.5], labels=['Milligant', 'Tuberculosis'])
plt.yticks(ticks=[0.5, 1.5], labels=['Milligant', 'Tuberculosis'])
plt.show()
plt.close()

# Learning Curve
train_sizes, train_scores, test_scores = learning_curve(
    classifier, X_train, y_train, cv=5, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10)
)
train_scores_mean = np.mean(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)

# Plot the learning curve
plt.figure(figsize=(10, 7))
plt.plot(train_sizes, train_scores_mean, 'o-', color='blue', label='Training score')
plt.plot(train_sizes, test_scores_mean, 'o-', color='red', label='Cross-validation score')
plt.title('Learning Curve')
plt.xlabel('Training Examples')
plt.ylabel('Score')
plt.legend(loc='best')
plt.show()
plt.close()

# Assuming classifier supports feature importance
if hasattr(classifier, 'feature_importances_'):
    feature_importance = classifier.feature_importances_
    features = dataset.columns[:-1]  # Feature names

    # Plot feature importance
    plt.figure(figsize=(10, 7))
    plt.barh(features, feature_importance, color='skyblue')
    plt.xlabel('Importance')
    plt.ylabel('Features')
    plt.title('Feature Importance')
    plt.show()
    plt.close()