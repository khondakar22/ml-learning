import tensorflow as tf
import numpy as np
from keras import utils

# --- IMPORTANT ---
# Define LABELS_MAP here, at the global level (outside any function)
# Make sure this matches EXACTLY what your train_generator.class_indices showed during training.
# Example: if class_indices was {'cats': 0, 'dogs': 1}
LABELS_MAP = {0: 'cat', 1: 'dog'}
# If class_indices was {'dogs': 0, 'cats': 1}, then it should be:
# LABELS_MAP = {0: 'dog', 1: 'cat'}
# Double-check this against your training script's output for `train_generator.class_indices`


def predict_image(image_path, model_path='predict_dog_cat_model.keras'): # <-- Use .keras here
    """
    Loads a saved Keras model and predicts if an image is a cat or a dog.
    Args:
        image_path (str): The path to the image file.
        model_path (str): The path to the saved .keras model file.
    Returns:
        str: The predicted class ('cat' or 'dog' or error message).
        float or None: The raw probability for the class associated with index 1, or None if error.
    """
    try:
        # Load the trained model
        model = tf.keras.models.load_model(model_path) # Keras handles .keras format automatically
        print(f"Model {model_path} loaded successfully.")

        # ... (rest of the prediction logic: load_img, img_to_array, rescale, predict, interpret) ...
        # Load and preprocess the image
        img = utils.load_img(image_path, target_size=(64, 64))
        img_array = utils.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction_probabilities = model.predict(img_array)
        raw_probability_class_1 = prediction_probabilities[0][0]
        # Determine which index belongs to 'dog' and 'cat' based on class_indices
   

        if raw_probability_class_1 > 0.5:
            predicted_label = LABELS_MAP.get(1, "Error: Class for index 1 not in LABELS_MAP")
        else:
            predicted_label = LABELS_MAP.get(0, "Error: Class for index 0 not in LABELS_MAP")
        
        if "Error:" in predicted_label:
            print(f"Warning: Could not map prediction index to label. Raw probability for class 1: {raw_probability_class_1:.4f}. Check LABELS_MAP.")

        return predicted_label, raw_probability_class_1

    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path} or image file not found at {image_path}")
        return "Error: File not found", None
    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return f"Error in prediction: {e}", None

if __name__ == '__main__':
    # ... (your main execution logic, making sure to call predict_image with the .keras model path)

    path_to_your_image = 'dataset/single_prediction/dog.jpeg'
    model_file_path = 'predict_dog_cat_model.keras' # <-- Ensure this matches

    predicted_class, probability = predict_image(path_to_your_image, model_file_path)
    # ... (print results)
    if probability is not None:
        print(f"The image at '{path_to_your_image}' is predicted as: {predicted_class}")
        print(f"The model's raw output (probability for class mapped to index '1') was: {probability:.4f}")
    else:
        print(f"Prediction failed for {path_to_your_image}.")