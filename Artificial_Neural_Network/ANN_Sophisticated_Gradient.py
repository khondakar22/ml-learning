import multiprocessing
multiprocessing.set_start_method('fork', force=True)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import pickle
import seaborn as sns

import os
# Setting the style for seaborn
sns.set_theme(style="whitegrid")
# Print the current working directory
print("Current Working Directory:", os.getcwd())
# Check tensorflow version
print("TensorFlow version:", tf.__version__)
# Data preprocessing
# Importing the dataset
dataset = pd.read_csv('Churn_Modelling.csv')
X = dataset.iloc[:, 3:-1].values
y = dataset.iloc[:, -1].values
# Encoding categorical data
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
# Encoding categorical data
labelencoder_X_2 = LabelEncoder()
X[:, 2] = labelencoder_X_2.fit_transform(X[:, 2])
# OneHotEncoding the Country column
ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(), [1])], remainder='passthrough')
X = np.array(ct.fit_transform(X))

#Save the fitted encoder
filename_ohe = 'onehot_encoder.pkl'
pickle.dump(ct, open(filename_ohe, 'wb'))
filename_le = 'label_encoder.pkl'
pickle.dump(labelencoder_X_2, open(filename_le, 'wb'))
# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
# Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Save the fitted scaler

filename = 'scaler.pkl'
pickle.dump(sc, open(filename, 'wb'))

# Building the ANN
# Initialising the ANN
# ann = tf.keras.models.Sequential()
# # Adding the input layer and the first hidden layer
# ann.add(tf.keras.layers.Dense(units=12, activation='relu'))
# ann.add(tf.keras.layers.Dropout(0.2))
# # Adding the second hidden layer
# ann.add(tf.keras.layers.Dense(units=12, activation='relu'))
# ann.add(tf.keras.layers.Dropout(0.2))
# # Adding the second hidden layer
# ann.add(tf.keras.layers.Dense(units=12, activation='relu'))
# ann.add(tf.keras.layers.Dropout(0.2))
# # Adding the third hidden layer
# ann.add(tf.keras.layers.Dense(units=6, activation='relu'))
# # Adding the output layer
# ann.add(tf.keras.layers.Dense(units=1, activation='sigmoid'))
ann = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
# Compiling the ANN
ann.compile(optimizer=tf.keras.optimizers.SGD(0.01), loss='mse', metrics=['accuracy'])

# Fitting the ANN to the Training set
ann.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=100)
# Predicting the Test set results
y_pred = ann.predict(X_test)
y_pred = (y_pred > 0.5)
print(np.concatenate((y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), axis=1))
ann.save('churn_model.h5')
print("Model saved as 'churn_model.h5'")
# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
# Testing a single prediction
# Predicting a single new observation with realistic values so that the model can make a 
# prediction and it should be convert the features to realist values
# Examle like this:
# Geography: France
# Credit Score: 600
# Gender: Male
# Age: 40
# Twnure: 3 years
# Balance: 60000
# Number of Products: 2
# Has Credit Card: Yes
# Is Active Member: Yes
# Estimated Salary: 50000
# Note: The values should be realistic and within the range of the training data
# Predicting a single new observation

new_observation = np.array([[1, 0, 0, 600, 1, 40, 3, 60000, 2, 1, 1, 50000]])
new_observation = sc.transform(new_observation)
prediction = ann.predict(new_observation)
prediction = (prediction > 0.5)
print("Predicted class for the new observation:", prediction)


