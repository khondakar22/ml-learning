import multiprocessing
multiprocessing.set_start_method('fork', force=True)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import os
# Setting the style for seabornin
sns.set_theme(style="whitegrid")
# Print the current working directory
print("Current Working Directory:", os.getcwd())

# Data preprocessing
# Importing the dataset
dataset = pd.read_csv('Restaurant_Reviews.tsv', delimiter='\t', quoting=3, encoding='utf-8')

# Step 1: Data Cleaning
import re
import nltk
import ssl
# Create an unverified SSL context
ssl._create_default_https_context = ssl._create_unverified_context

# Download the stopwords resource
nltk.download('stopwords', download_dir='/Users/riyad/2025/Python_ML/.venv/nltk_data')
nltk.data.path.append('/Users/riyad/2025/Python_ML/.venv/nltk_data')

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()
corpus = []
for i in range(0, len(dataset)):
    review = re.sub('[^a-zA-Z]', ' ', dataset['Review'][i])
    review = review.lower()
    review = review.split()
    all_stopwords = set(stopwords.words('english'))
    # Adding custom stopwords (e.g., 'not', 'no', 'never')
    all_stopwords -= {'not', 'no', 'never'}
    # Note: You can add more custom stopwords as needed
    custom_stopwords = list(all_stopwords)
    # Adding custom stopwords to the set
    all_stopwords = set(custom_stopwords)
    # Stemming
    review = [ps.stem(word) for word in review if not word in set(all_stopwords)]
    review = ' '.join(review)
    corpus.append(review)

for i in range(0, 10):
    print("Original review:", dataset['Review'][i])  # Print the original review
    print("Cleaned review:", corpus[i])  # Print the cleaned review


# # Step 2: Creating the Bag of Words model
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=1500)
X = cv.fit_transform(corpus).toarray()
y = dataset.iloc[:, -1].values

# # Step 3: Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
# Step 4: Training the Naive Bayes model on the Training set

from sklearn.naive_bayes import GaussianNB
classifier = GaussianNB()
classifier.fit(X_train, y_train)
# Step 5: Predicting the Test set results
y_pred = classifier.predict(X_test)
print(np.concatenate((y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), 1))

# Step 4:  Training the K-Nearest Neighbors model on the Training set

# from sklearn.neighbors import KNeighborsClassifier
# knn_classifier = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
# knn_classifier.fit(X_train, y_train)
# # Step 5: Predicting the Test set results
# knn_y_pred = knn_classifier.predict(X_test)
# print(np.concatenate((knn_y_pred.reshape(len(knn_y_pred), 1), y_test.reshape(len(y_test), 1)), 1))

# Step 4: Training the Random Forest model on the Training set
# from sklearn.ensemble import RandomForestClassifier
# rf_classifier = RandomForestClassifier(n_estimators=100, random_state=0)
# rf_classifier.fit(X_train, y_train)

# rf_y_pred = rf_classifier.predict(X_test)
# print(np.concatenate((rf_y_pred.reshape(len(rf_y_pred), 1), y_test.reshape(len(y_test), 1)), 1))

#Step 4: Training the Decision Tree model on the Training set
# from sklearn.tree import DecisionTreeClassifier
# dt_classifier = DecisionTreeClassifier(criterion='entropy', random_state=0)
# dt_classifier.fit(X_train, y_train)
# # # Step 5: Predicting the Test set results
# dt_y_pred = dt_classifier.predict(X_test)
# print(np.concatenate((dt_y_pred.reshape(len(dt_y_pred), 1), y_test.reshape(len(y_test), 1)), 1))

# Predicting a single new result
new_review = 'This restaurant is so amazing'
new_review = re.sub('[^a-zA-Z]', ' ', new_review)
new_review = new_review.lower()
new_review = new_review.split()
all_stopwords = set(stopwords.words('english'))
# Adding custom stopwords (e.g., 'not', 'no', 'never')
all_stopwords -= {'not', 'no', 'never'}
# Note: You can add more custom stopwords as needed
custom_stopwords = list(all_stopwords)
# Adding custom stopwords to the set
all_stopwords = set(custom_stopwords)
# Stemming
new_review = [ps.stem(word) for word in review if not word in set(all_stopwords)]
new_review = ' '.join(new_review)
new_review = cv.transform([new_review]).toarray()
new_pred = classifier.predict(new_review)  # Updated to use the correct classifier
# Show review positive or negative
if new_pred == 1:
    print("The review is positive.")
else:
    print("The review is negative.")
# # Step 6: Making the Confusion Matrix
from sklearn.metrics import confusion_matrix, accuracy_score
# cm = confusion_matrix(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:", cm)
print("Accuracy Score:", accuracy_score(y_test, y_pred))  # Updated to use the correct predictions
# Visualising the Confusion Matrix
# Displaying the confusion matrix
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
# Accuracy Score
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
plt.figure(figsize=(10, 7))
plt.text(0.5, 0.5, f'Accuracy: {accuracy * 100:.2f}%', fontsize=20, ha='center', va='center')
plt.title('Accuracy Score')
plt.axis('off')
plt.show()
plt.close()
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
plt.xticks(ticks=[0, 1], labels=['Milligant', 'Tuberculosis'])
plt.yticks(ticks=[0, 1], labels=['Milligant', 'Tuberculosis'])
plt.title('Classification Report for Milligant vs Tuberculosis')
plt.show()
plt.close()
