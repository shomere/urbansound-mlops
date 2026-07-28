# src/prediction.py
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from src.preprocessing import preprocess_single_file

WEIGHTS_PATH = 'models/urbansound_mobilenetv2.weights.h5'

CLASS_NAMES = [
    'air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling',
    'engine_idling', 'gun_shot', 'jackhammer', 'siren', 'street_music'
]

def build_model():
    """Must exactly match the architecture built in the training notebook."""
    base_model = MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights=None)
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(10, activation='softmax')
    ])
    return model

model = build_model()
model.load_weights(WEIGHTS_PATH)

def predict_single(file_path):
    """Given a path to a .wav file, return predicted class name and confidence."""
    processed = preprocess_single_file(file_path)
    probs = model.predict(processed, verbose=0)[0]
    predicted_idx = probs.argmax()
    return {
        'class': CLASS_NAMES[predicted_idx],
        'confidence': float(probs[predicted_idx]),
        'all_probabilities': {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)}
    }
def reload_weights():
    """Reload the latest weights from disk into the live serving model."""
    model.load_weights(WEIGHTS_PATH)
