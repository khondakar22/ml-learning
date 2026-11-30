import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer

# Load the saved model
loaded_model = tf.keras.models.load_model('churn_model.h5')
print("Loaded model from disk")

# Load the saved scaler
loaded_scaler = pickle.load(open('scaler.pkl', 'rb'))
print("Loaded scaler from disk")

# Load the saved OneHotEncoder
loaded_onehot_encoder = pickle.load(open('onehot_encoder.pkl', 'rb'))
print("Loaded OneHotEncoder from disk")

# Load the saved LabelEncoder for Gender
loaded_labelencoder_gender = pickle.load(open('label_encoder.pkl', 'rb'))
print("Loaded LabelEncoder (Gender) from disk")


# Function to preprocess a single new observation
def preprocess_new_data(geography, credit_score, gender, age, tenure, balance, num_products, has_credit_card, is_active_member, estimated_salary):
    # Create a DataFrame with the new data
    new_data = pd.DataFrame({
        'Geography': [geography],
        'CreditScore': [credit_score],
        'Gender': [gender],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_products],
        'HasCrCard': [has_credit_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })

    # Select the features in the original order
    X_new = new_data[['Geography', 'CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']].values

    # Apply Label Encoding to Gender (which is at index 2)
    X_new[:, 2] = loaded_labelencoder_gender.transform(X_new[:, 2])

    # Apply the loaded ColumnTransformer to the entire preprocessed X_new
    X_transformed = loaded_onehot_encoder.transform(X_new)

    # Apply Feature Scaling to the entire transformed array
    X_scaled = loaded_scaler.transform(X_transformed)

    return X_scaled
# Example of making a prediction for a new observation
new_geography = 'France'
new_credit_score = 600
new_gender = 'Male'
new_age = 40
new_tenure = 3
new_balance = 60000
new_num_products = 2
new_has_credit_card = 1
new_is_active_member = 1
new_estimated_salary = 50000

processed_input = preprocess_new_data(new_geography, new_credit_score, new_gender, new_age, new_tenure, new_balance, new_num_products, new_has_credit_card, new_is_active_member, new_estimated_salary)

# Make the prediction
prediction = loaded_model.predict(processed_input)
prediction = (prediction > 0.5)
print("Predicted class for the new observation:", prediction)