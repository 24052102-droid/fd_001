# ============================================================
# FD003 TRAINING FILE — CNN + LSTM (PyTorch)
# ============================================================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib, os

# ================= CONFIG =================

TRAIN_PATH = "train_FD003.txt"
MODEL_DIR = "models"

MODEL_PATH = os.path.join(MODEL_DIR, "fd003_cnn_lstm.pt")
SCALER_PATH = os.path.join(MODEL_DIR, "fd003_scaler.save")
YSTATS_PATH = os.path.join(MODEL_DIR, "fd003_y_stats.npz")

WINDOW = 30
EPOCHS = 25
BATCH_SIZE = 64
LR = 1e-3
RUL_CAP = 125

# ================= LOAD =================

cols = (
    ["unit", "cycle", "op1", "op2", "op3"] +
    [f"sensor_{i}" for i in range(1, 22)]
)

df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None, names=cols)

# ================= RUL =================

max_cycle = df.groupby("unit")["cycle"].max()
df["RUL"] = max_cycle[df["unit"]].values - df["cycle"].values
df["RUL"] = df["RUL"].clip(upper=RUL_CAP)

# ================= DROP =================

DROP_SENSORS = [
    "sensor_1","sensor_5","sensor_6",
    "sensor_10","sensor_16",
    "sensor_18","sensor_19"
]

df.drop(columns=DROP_SENSORS + ["op1","op2","op3"], inplace=True)

features = [c for c in df.columns if c not in ["unit","cycle","RUL"]]

# ================= SCALE =================

scaler = StandardScaler()
df[features] = scaler.fit_transform(df[features])

# ================= SPLIT =================

units = df.unit.unique()
train_units, val_units = train_test_split(units, test_size=0.2, random_state=42)

train_df = df[df.unit.isin(train_units)]
val_df   = df[df.unit.isin(val_units)]

# ================= WINDOWING =================

def make_windows(df):
    X, y = [], []
    for u in df.unit.unique():
        g = df[df.unit == u]
        if len(g) <= WINDOW:
            continue
        vals = g[features].values
        rul  = g["RUL"].values
        for i in range(len(vals) - WINDOW):
            X.append(vals[i:i+WINDOW])
            y.append(rul[i+WINDOW])
    return np.array(X), np.array(y)

X_train, y_train = make_windows(train_df)
X_val, y_val     = make_windows(val_df)

# ================= TARGET NORM =================

y_mean, y_std = y_train.mean(), y_train.std()
y_train = (y_train - y_mean) / y_std
y_val   = (y_val   - y_mean) / y_std

# ================= DATASET =================

class CMAPSSDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

# ================= MODEL =================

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

# ================= TRAIN =================

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNNLSTM(len(features)).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
criterion = nn.SmoothL1Loss()

train_loader = DataLoader(CMAPSSDataset(X_train, y_train), BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(CMAPSSDataset(X_val, y_val), BATCH_SIZE)

os.makedirs(MODEL_DIR, exist_ok=True)

for epoch in range(EPOCHS):
    model.train()
    for X, y in train_loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X, y in val_loader:
            p = model(X.to(device)).cpu().numpy()
            preds.extend(p * y_std + y_mean)
            trues.extend(y.numpy() * y_std + y_mean)

    rmse = np.sqrt(mean_squared_error(trues, preds))
    print(f"Epoch {epoch+1}/{EPOCHS} | Val RMSE: {rmse:.2f}")

# ================= SAVE =================

torch.save(model.state_dict(), MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)
np.savez(YSTATS_PATH, mean=y_mean, std=y_std)
# SAVE ONLY STATE_DICT (CORRECT)
torch.save(model.state_dict(), MODEL_PATH)


print("✅ FD003 MODEL + SCALER SAVED")
