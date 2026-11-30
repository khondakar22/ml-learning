import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
from matplotlib.colors import ListedColormap
# Setting the style for seaborn
sns.set_theme(style="whitegrid")

# Importing the dataset
dataset = pd.read_csv('Social_Network_Ads.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# Splitting the dataset into the Training set and Test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Fitting Random Forest to the Training set
classifier = RandomForestClassifier(n_estimators=100, criterion='entropy', random_state=0)
# Fitting the classifier to the Training set
classifier.fit(X_train, y_train)
# Predicting the Test set results
y_pred = classifier.predict(X_test)
# Display the predicted values
print("Predicted values:", np.concatenate((y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), axis=1))
# Display the actual values wiht orginial values
print("Actual values:", np.concatenate((y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), axis=1))
# Display the predicted values with original values
print("Predicted values with original values:", np.concatenate((X_test, y_pred.reshape(len(y_pred), 1)), axis=1))
# Display the actual values with original values
print("Actual values with original values:", np.concatenate((X_test, y_test.reshape(len(y_test), 1)), axis=1))
# Making the Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
# Visualising the Training set results
X_set, y_set = scaler.inverse_transform(X_train), y_train  # Inverse transform the scaled training data
X1, X2 = np.meshgrid(
    np.arange(start=X_set[:, 0].min() - 10, stop=X_set[:, 0].max() + 10, step=0.25),
    np.arange(start=X_set[:, 1].min() - 1000, stop=X_set[:, 1].max() + 1000, step=0.25)
)
# Predict for each point on the grid using the scaled values
Z = classifier.predict(scaler.transform(np.array([X1.ravel(), X2.ravel()]).T)).reshape(X1.shape)
plt.contourf(X1, X2, Z, alpha=0.75, cmap=ListedColormap(['#FA8072', '#1E90FF']))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
# Plot the original (inverse-transformed) training points
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(
        X_set[y_set == j, 0], X_set[y_set == j, 1],
        c=ListedColormap(['#FA8072', '#1E90FF'])(i), label=j
    )
plt.title('Decision Tree (Training set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()

# Visualising the Test set results
X_set, y_set = scaler.inverse_transform(X_test), y_test  # Inverse transform the scaled test data
X1, X2 = np.meshgrid(
    np.arange(start=X_set[:, 0].min() - 1, stop=X_set[:, 0].max() + 1, step=0.25),
    np.arange(start=X_set[:, 1].min() - 1, stop=X_set[:, 1].max() + 1, step=0.25)
)
# Predict for each point on the grid using the scaled values
Z = classifier.predict(scaler.transform(np.array([X1.ravel(), X2.ravel()]).T)).reshape(X1.shape)
plt.contourf(X1, X2, Z, alpha=0.75, cmap=ListedColormap(['#FA8072', '#1E90FF']))
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
# Plot the original (inverse-transformed) test points
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(
        X_set[y_set == j, 0], X_set[y_set == j, 1],
        c=ListedColormap(['#FA8072', '#1E90FF'])(i), label=j
    )
plt.title('Decision Tree (Test set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()

# Visualising the Confusion Matrix
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks(ticks=[0.5, 1.5], labels=['Not Purchased', 'Purchased'])
plt.yticks(ticks=[0.5, 1.5], labels=['Not Purchased', 'Purchased'])
plt.show()
# Accuracy Score
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
# Displaying the accuracy score
plt.figure(figsize=(10, 7))
plt.text(0.5, 0.5, f'Accuracy: {accuracy * 100:.2f}%', fontsize=20, ha='center', va='center')
plt.title('Accuracy Score')
plt.axis('off')
plt.show()
# Displaying the classification report
from sklearn.metrics import classification_report
report = classification_report(y_test, y_pred)
print(report)
# Displaying the classification report as a heatmap
report_df = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
plt.figure(figsize=(10, 7))
sns.heatmap(report_df.iloc[:-1, :].T, annot=True, cmap='Blues', cbar=False)
plt.title('Classification Report')
plt.xlabel('Metrics')
plt.ylabel('Classes')
plt.xticks(ticks=[0, 1], labels=['Not Purchased', 'Purchased'])
plt.yticks(ticks=[0, 1], labels=['Not Purchased', 'Purchased'])
plt.show()
# Displaying the ROC curve
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import RocCurveDisplay
y_prob = classifier.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(10, 7))
plt.plot(fpr, tpr, color='blue', label='ROC curve (area = %0.2f)' % roc_auc)
plt.plot([0, 1], [0, 1], color='red', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
plt.show()
# Displaying the precision-recall curve
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import PrecisionRecallDisplay
precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
plt.figure(figsize=(10, 7))
plt.plot(recall, precision, color='blue', label='Precision-Recall curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc='lower left')
plt.show()  
# Displaying the feature importance
from sklearn.inspection import permutation_importance
result = permutation_importance(classifier, X_test, y_test, n_repeats=10, random_state=42)
sorted_idx = result.importances_mean.argsort()[::-1]
plt.figure(figsize=(10, 7))
plt.bar(range(len(sorted_idx)), result.importances_mean[sorted_idx], yerr=result.importances_std[sorted_idx], align='center')
plt.xticks(range(len(sorted_idx)), sorted_idx)
plt.xlabel('Feature Index')
plt.ylabel('Importance')
plt.title('Feature Importance')
plt.show()
# Displaying the learning curve
from sklearn.model_selection import learning_curve
train_sizes, train_scores, test_scores = learning_curve(classifier, X_train, y_train, cv=5, n_jobs=-1,
                                                         train_sizes=np.linspace(0.1, 1.0, 10))
train_scores_mean = np.mean(train_scores, axis=1)
train_scores_std = np.std(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)
test_scores_std = np.std(test_scores, axis=1)
plt.figure(figsize=(10, 7))
plt.plot(train_sizes, train_scores_mean, 'o-', color='blue', label='Training score')
plt.plot(train_sizes, test_scores_mean, 'o-', color='red', label='Cross-validation score')
plt.fill_between(train_sizes, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std,
                 alpha=0.1, color='blue')
plt.fill_between(train_sizes, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std,
                 alpha=0.1, color='red')
plt.title('Learning Curve')
plt.xlabel('Training examples')
plt.ylabel('Score')
plt.legend(loc='best')
plt.show()
# Displaying the validation curve
from sklearn.model_selection import validation_curve
param_range = np.arange(1, 11)
train_scores, test_scores = validation_curve(classifier, X_train, y_train, param_name='max_depth', param_range=param_range,
                                               cv=5, scoring='accuracy')
train_scores_mean = np.mean(train_scores, axis=1)
train_scores_std = np.std(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)
test_scores_std = np.std(test_scores, axis=1)
plt.figure(figsize=(10, 7))
plt.plot(param_range, train_scores_mean, 'o-', color='blue', label='Training score')
plt.plot(param_range, test_scores_mean, 'o-', color='red', label='Cross-validation score')
plt.fill_between(param_range, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std,
                 alpha=0.1, color='blue')
plt.fill_between(param_range, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std,
                 alpha=0.1, color='red')
plt.title('Validation Curve')
plt.xlabel('Parameter C')
plt.ylabel('Score')
plt.legend(loc='best')
plt.show()
