import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

print("🔧 Training enhanced models for addition, subtraction, multiplication, and division")

data = {
    0: {  # Addition
        'X': [],
        'y': [],
        'samples': [
            (1, 1), (2, 3), (5, 7), (10, 15), (20, 30),
            (8, 12), (14, 6), (25, 35), (50, 60), (100, 200),
            (0, 0), (3, 8), (9, 1), (6, 4), (7, 7)
        ],
        'operation': lambda a, b: a + b,
        'feature_func': lambda a, b: [a, b]
    },
    1: {  # Subtraction
        'X': [],
        'y': [],
        'samples': [
            (5, 2), (10, 4), (15, 7), (30, 10), (100, 50),
            (20, 19), (99, 33), (60, 45), (8, 8), (3, 1),
            (40, 20), (70, 60), (6, 5), (9, 3), (12, 12)
        ],
        'operation': lambda a, b: a - b,
        'feature_func': lambda a, b: [a, b]
    },
    2: {  # Multiplication
        'X': [],
        'y': [],
        'samples': [
            (2, 3), (4, 5), (6, 7), (10, 10), (8, 3),
            (12, 2), (15, 15), (11, 11), (7, 8), (9, 6),
            (1, 0), (0, 0), (13, 13), (20, 5), (25, 4)
        ],
        'operation': lambda a, b: a * b,
        'feature_func': lambda a, b: [a, b, a * b]
    },
    3: {  # Division
        'X': [],
        'y': [],
        'samples': [
            (8, 2), (9, 3), (100, 10), (30, 5), (12, 4),
            (18, 6), (21, 3), (49, 7), (64, 8), (81, 9),
            (100, 25), (36, 6), (10, 2), (15, 5), (45, 15)
        ],
        'operation': lambda a, b: a / b,
        'feature_func': lambda a, b: [a, b, a / b if b != 0 else 0]
    }
}

# Prepare training data with enhanced features
for op_code, info in data.items():
    for a, b in info['samples']:
        info['X'].append(info['feature_func'](a, b))
        info['y'].append(info['operation'](a, b))
    info['X'] = np.array(info['X'])
    info['y'] = np.array(info['y'])

# Train models and save them
models = {}
for op_code, info in data.items():
    model = LinearRegression()
    model.fit(info['X'], info['y'])
    models[op_code] = model
    print(f"\nTrained enhanced model for op_code {op_code} ({['+', '-', '*', '/'][op_code]}):")
    print(f"  Coefficients: {model.coef_}")
    print(f"  Intercept: {model.intercept_:.4f}")

    # Save model to file
    filename = f'model_op_{op_code}.pkl'
    joblib.dump(model, filename)
    print(f"Model saved as '{filename}'")

# Load models from files
loaded_models = {}
for op_code in data.keys():
    filename = f'model_op_{op_code}.pkl'
    loaded_models[op_code] = joblib.load(filename)
print("\nAll models loaded from files.")

def predict_with_loaded_models(a, b, op_code):
    features = data[op_code]['feature_func'](a, b)
    model = loaded_models[op_code]
    return model.predict(np.array([features]))[0]

# Test predictions with loaded models
test_inputs = [
    (4, 6, 0),    # 4 + 6
    (10, 3, 1),   # 10 - 3
    (5, 5, 2),    # 5 * 5
    (9, 3, 3),    # 9 / 3
    (25, 5, 1),   # 25 - 5
    (7, 7, 0),    # 7 + 7
    (13, 13, 2),  # 13 * 13
    (100, 20, 3), # 100 / 20
]

print("\nPredictions with loaded models:")
ops = ['+', '-', '*', '/']
for a, b, op_code in test_inputs:
    pred = predict_with_loaded_models(a, b, op_code)
    print(f"  Input: {a} {ops[op_code]} {b} → Predicted Result: {pred:.2f}")

# Additional new prediction example
a, b, op_code = 18, 9, 3
new_pred = predict_with_loaded_models(a, b, op_code)
print(f"\nNew Prediction with loaded model:")
print(f"  Input: {a} {ops[op_code]} {b} → Output: {new_pred:.2f}")
