# test_predictions.py
from src.prediction import predict_single

test_files = {
    '73524-0-0-73.wav': 'air_conditioner',
    '54086-1-1-0.wav': 'car_horn',
    '197554-2-0-3.wav': 'children_playing',
    '7965-3-22-0.wav': 'dog_bark',
    '181624-4-0-0.wav': 'drilling',
    '141240-5-0-0.wav': 'engine_idling',
    '157207-6-10-0.wav': 'gun_shot',
    '188813-7-1-0.wav': 'jackhammer',
    '93567-8-0-16.wav': 'siren',
    '115418-9-0-20.wav': 'street_music',
}

correct = 0
for filename, true_class in test_files.items():
    result = predict_single(f'data/test/{filename}')
    predicted = result['class']
    is_correct = predicted == true_class
    correct += is_correct
    print(f"{filename:25s} true={true_class:18s} pred={predicted:18s} conf={result['confidence']:.3f} {'✓' if is_correct else '✗'}")

print(f"\n{correct}/10 correct ({correct*10}%)")