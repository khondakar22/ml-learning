# Importing the libaries
import tensorflow as tf
from keras.src.legacy.preprocessing.image import ImageDataGenerator
  
print(tf.__version__)
print(tf.keras.__version__)
# Part 1 - Data Preprocessing
# Preprocessing the Training set
train_datagen = ImageDataGenerator(rescale=1./255,
                                    shear_range=0.2,
                                    zoom_range=0.2,
                                    horizontal_flip=True)
train_generator = train_datagen.flow_from_directory('dataset/training_set',
                                                     target_size=(64, 64),
                                                     batch_size=32,
                                                     class_mode='binary')
# Preprocessing the Test set
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory('dataset/test_set',
                                                   target_size=(64, 64),
                                                   batch_size=32,
                                                   class_mode='binary')
# Part 2 - Building the CNN
# Initialising the CNN
cnn = tf.keras.models.Sequential()
# Step 1 - Convolution
cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu', input_shape=[64, 64, 3]))
# Step 2 - Pooling
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))
# Adding a second convolutional layer
cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu'))
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))
# Adding a third convolutional layer
cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu'))
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))
# Step 3 - Flattening
cnn.add(tf.keras.layers.Flatten())
# Step 4 - Full Connection
cnn.add(tf.keras.layers.Dense(units=128, activation='relu'))
# Step 5 - Output Layer
cnn.add(tf.keras.layers.Dense(units=1, activation='sigmoid')) 

# Part 3 - Training the CNN
# Compiling the CNN
cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

from keras.src.callbacks import EarlyStopping
early_stopping_callback = EarlyStopping(
    monitor='val_loss',  # Monitor validation loss
    patience=5,         # Number of epochs with no improvement after which training will be stopped
    verbose=1,
    restore_best_weights=True  # Restores model weights from the epoch with the best value of the monitored quantity.
)


# Training the CNN on the Training set and evaluating it on the Test set
cnn.fit(x=train_generator,
        validation_data=test_generator,
        epochs=100, 
        steps_per_epoch=len(train_generator),
        validation_steps=len(test_generator),
        callbacks=[early_stopping_callback])  # Add the callback here
# Part 4 - Making a single prediction
import numpy as np
from keras import utils
test_image = utils.load_img('dataset/single_prediction/cat.jpeg', target_size=(64, 64))
test_image = utils.img_to_array(test_image)
test_image = test_image / 255.0
test_image = np.expand_dims(test_image, axis=0)
result = cnn.predict(test_image)
class_indices = train_generator.class_indices
print(f"Class_indices from training: {class_indices}")

# Determine which index belongs to 'dog' and 'cat' based on class_indices
labels_map = {v: k for k, v in class_indices.items()}
print(f"Labels map (index to name): {labels_map}")

threshold = 0.5  # Define the threshold for prediction
if result[0][0] > threshold: # Thresholding the probability
    # This means the model predicts it's the class associated with index 1
    prediction = labels_map.get(1, "Unknown class for index 1")
else:
    # This means the model predicts it's the class associated with index 0
    prediction = labels_map.get(0, "Unknown class for index 0")

print(f'The prediction is: {prediction}')
print(f'Raw prediction output (probability for class 1): {result[0][0]}')

# Save the model
cnn.save('predict_dog_cat_model.keras')
print("Model saved as predict_dog_cat_model.keras")
