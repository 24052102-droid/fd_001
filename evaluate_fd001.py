# =========================================================
# FD001 EVALUATION: TRUE RUL vs PREDICTED RUL
# =========================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from tensorflow.keras.layers import Layer
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ================= CONFIG =================

MODEL_PATH  = "models/fd001_best_model.keras"
SCALER_PATH = "models/fd001_scaler.save"

TEST_DATA_PATH = "test_FD001.txt"
TRUE_RUL_PATH  = "RUL_FD001.txt"

WINDOW_SIZE = 50
MAX_RUL = 125

SENSOR_COLS = [
    "sensor_2","sensor_3","sensor_4",
    "sensor_7","sensor_9","sensor_11",
    "sensor_12","sensor_14","sensor_17"
]

# ================= CUSTOM ATTENTION =================

class TemporalAttention(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], input_shape[-1]))
        self.b = self.add_weight(shape=(input_shape[-1],))
        self.u = self.add_weight(shape=(input_shape[-1], 1))

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, 1) + self.b)
        weights = tf.nn.softmax(tf.tensordot(score, self.u, 1), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

# ================= LOAD MODEL & SCALER =================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    custom_objects={"TemporalAttention": TemporalAttention}
)

scaler = joblib.load(SCALER_PATH)

# ================= LOAD DATA =================

test_df = pd.read_csv(TEST_DATA_PATH, sep=r"\s+", header=None)
test_df.columns = (
    ["engine_id","cycle","altitude","mach","throttle"]
    + [f"sensor_{i}" for i in range(1,22)]
)

true_rul = pd.read_csv(TRUE_RUL_PATH, header=None, names=["true_RUL"])

engine_ids = sorted(test_df.engine_id.unique())

assert len(engine_ids) == len(true_rul), "Engine count mismatch!"

# ================= HELPER FUNCTION =================

def prepare_window(X):
    if len(X) < WINDOW_SIZE:
        pad = np.repeat(X[0:1], WINDOW_SIZE - len(X), axis=0)
        X = np.vstack([pad, X])
    else:
        X = X[-WINDOW_SIZE:]
    return X

# ================= PREDICT FOR EACH ENGINE =================

predictions = []

for idx, eid in enumerate(engine_ids):
    eng = test_df[test_df.engine_id == eid].sort_values("cycle")
    X = eng[SENSOR_COLS].values

    X = prepare_window(X)
    X = scaler.transform(X)
    X = np.clip(X, -5, 5)
    X = X.reshape(1, WINDOW_SIZE, len(SENSOR_COLS))

    pred_rul = float(model.predict(X, verbose=0)[0][0])
    pred_rul = max(0, min(MAX_RUL, pred_rul))

    predictions.append(pred_rul)

# ================= METRICS =================

y_true = true_rul["true_RUL"].values
y_pred = np.array(predictions)

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)

# ================= RESULTS TABLE =================

results = pd.DataFrame({
    "Engine_ID": engine_ids,
    "True_RUL": y_true,
    "Predicted_RUL": y_pred,
    "Absolute_Error": np.abs(y_true - y_pred)
})

# ================= OUTPUT =================

print("\n=========== FD001 RUL EVALUATION ===========")
print(f"Total Engines : {len(engine_ids)}")
print(f"RMSE          : {rmse:.3f}")
print(f"MAE           : {mae:.3f}")
print("==========================================\n")

print("Sample Results (first 10 engines):\n")
print(results.to_string(index=False))

# Optional: save to CSV
results.to_csv("fd001_rul_comparison.csv", index=False)
print("\n✅ Full comparison saved as fd001_rul_comparison.csv")