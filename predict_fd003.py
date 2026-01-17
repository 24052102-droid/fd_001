import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib

# ================= CONFIG =================

MODEL_PATH  = "models/fd003_cnn_lstm.pt"
SCALER_PATH = "models/fd003_scaler.save"
YSTATS_PATH = "models/fd003_y_stats.npz"
DATA_PATH   = "test_FD003.txt"

WINDOW = 30
MAX_RUL = 125

# ================= MODEL (MUST MATCH TRAINING) =================

class CNNLSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, 64, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Conv1d(64, 64, 3, padding=1),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(64, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1]).squeeze()

# ================= LOAD TEST DATA =================

cols = (
    ["engine_id", "cycle", "op1", "op2", "op3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None, names=cols)

# ================= DROP SAME AS TRAINING =================

DROP_SENSORS = [
    "sensor_1","sensor_5","sensor_6",
    "sensor_10","sensor_16",
    "sensor_18","sensor_19"
]

df.drop(columns=DROP_SENSORS + ["op1","op2","op3"], inplace=True)

FEATURES = [c for c in df.columns if c not in ["engine_id","cycle"]]

# ================= LOAD SCALER & STATS =================

scaler = joblib.load(SCALER_PATH)
y_stats = np.load(YSTATS_PATH)
y_mean, y_std = y_stats["mean"], y_stats["std"]

df[FEATURES] = scaler.transform(df[FEATURES])

# ================= USER INPUT =================

eid = int(input("Enter Engine ID: "))
eng = df[df.engine_id == eid]

if eng.empty or len(eng) < WINDOW:
    print("Invalid Engine ID or insufficient data")
    exit()

# ================= PREP INPUT =================

X = eng.iloc[-WINDOW:][FEATURES].values
X = torch.tensor(X, dtype=torch.float32).unsqueeze(0)

# ================= LOAD MODEL =================

device = "cpu"
model = CNNLSTM(len(FEATURES)).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# ================= PREDICT =================

with torch.no_grad():
    pred_norm = model(X).item()

pred = pred_norm * y_std + y_mean
pred = max(0, min(MAX_RUL, pred))
health = (pred / MAX_RUL) * 100

# ================= OUTPUT =================

print("========== FD003 RESULT ==========")
print(f"Engine ID      : {eid}")
print(f"Predicted RUL  : {pred:.2f}")
print(f"Health (%)     : {health:.2f}")
print("=================================")
