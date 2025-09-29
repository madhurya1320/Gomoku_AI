import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from glob import glob
import numpy as np
import os
from tqdm import tqdm
from datetime import datetime

# Board dimensions
BOARD_SIZE = 15

# Directory structure for various datasets
DATASET_PATHS = [
    '/kaggle/input/gomoku2024-22ndapril-1251am/gomocup2024results/*.npz',
    '/kaggle/input/gomoku2023/gomocup2023results/*.npz',
    '/kaggle/input/gomuku2022dataset/gomocup2022results/*.npz'
]

MODEL_PATHS = [
    '/kaggle/input/model_0/keras/default/1/22_0218.keras',
    '/kaggle/input/model_2023/keras/default/1/22_03091.keras'
]

def load_dataset(file_pattern):
    """
    Load all data samples from a given .npz file pattern.
    """
    files = glob(file_pattern)
    input_data, output_data = [], []
    for path in tqdm(files, desc="Loading dataset"):
        with np.load(path) as data:
            input_data.extend(data['inputs'])
            output_data.extend(data['outputs'])
    x = np.array(input_data, dtype=np.float32).reshape((-1, BOARD_SIZE, BOARD_SIZE, 1))
    y = np.array(output_data, dtype=np.float32).reshape((-1, BOARD_SIZE * BOARD_SIZE))
    return x, y

def build_cnn_model(input_shape=(BOARD_SIZE, BOARD_SIZE, 1)):
    """
    Builds a convolutional neural network tailored for Gomoku move prediction.
    """
    model = models.Sequential([
        layers.Conv2D(64, kernel_size=7, activation='relu', padding='same', input_shape=input_shape),
        layers.Conv2D(64, kernel_size=7, activation='relu', padding='same'),
        layers.Conv2D(128, kernel_size=7, activation='relu', padding='same'),
        layers.Conv2D(64, kernel_size=7, activation='relu', padding='same'),
        layers.Conv2D(64, kernel_size=7, activation='relu', padding='same'),
        layers.Conv2D(1, kernel_size=1, padding='same'),  # No activation here
        layers.Reshape((BOARD_SIZE * BOARD_SIZE,)),
        layers.Activation('sigmoid')
    ])
    return model

def train_model(model, x_train, y_train, x_val, y_val, model_suffix):
    """
    Compiles and trains the model with appropriate callbacks.
    """
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    os.makedirs('models', exist_ok=True)
    model_name = datetime.now().strftime('%d_%H%M%S') + model_suffix

    history = model.fit(
        x=x_train,
        y=y_train,
        batch_size=256,
        epochs=10,
        validation_data=(x_val, y_val),
        callbacks=[
            callbacks.ModelCheckpoint(
                filepath=f'./models/{model_name}.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_accuracy',
                factor=0.2,
                patience=5,
                verbose=1
            )
        ]
    )
    return history

# Process each dataset and train a model on it
for idx, dataset_path in enumerate(DATASET_PATHS):
    x_data, y_data = load_dataset(dataset_path)
    x_train, x_val, y_train, y_val = train_test_split(x_data, y_data, test_size=0.2, random_state=2025)
    del x_data, y_data  # free memory

    if idx < len(MODEL_PATHS):
        model = tf.keras.models.load_model(MODEL_PATHS[idx])
    else:
        model = build_cnn_model()

    # Always recompile after loading
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    train_model(model, x_train, y_train, x_val, y_val, model_suffix=str(idx))
