import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split

class LinearClassifier(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)
    
class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_T = nn.Parameter(torch.zeros(1))  # T = 1

    @property
    def T(self):
        return torch.exp(self.log_T)

    def forward(self, logits):
        return logits / self.T

def compute_accuracy(model, X, y, device="cpu"):
    model.eval()
    X = X.to(device)
    y = y.to(device)

    with torch.no_grad():
        logits = model(X)
        preds = logits.argmax(dim=1)
        correct = (preds == y).sum().item()
        total = y.size(0)
        acc = correct / total

    return acc

def train_val_split(features, labels, val_ratio=0.2, seed=0):
    idx = np.arange(len(labels))

    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_ratio,
        stratify=labels.numpy(),
        random_state=seed
    )

    return (
        features[train_idx], labels[train_idx],
        features[val_idx], labels[val_idx]
    )

def calibrate_temperature(model, X_val, y_val, device="cpu", lr=0.01, epochs=10):
    model.eval()
    X_val = X_val.to(device)
    y_val = y_val.to(device)
    
    scaler = TemperatureScaler().to(device)
    optimizer = torch.optim.LBFGS([scaler.log_T], lr=lr)

    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        logits = model(X_val)
        loss = criterion(scaler(logits), y_val)
        loss.backward()
        return loss

    for _ in range(epochs):
        optimizer.step(closure)

    print(f"Calibrated Temperature T = {scaler.T.item():.4f}")
    return scaler

def train_classifier(
    X_train, y_train,
    num_classes,
    epochs=50,
    lr=1e-4,
    batch_size=32,
    device="cpu"
):
    model = LinearClassifier(X_train.shape[1], num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * X_batch.size(0)

        epoch_loss /= len(dataset)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}")

    return model

@torch.no_grad()
def compute_confidence(model, features, scaler=None, device="cpu"):
    model.eval()
    features = features.to(device)
    logits = model(features)
    logits = scaler(logits) if scaler else logits
    probs = torch.softmax(logits, dim=1)
    return probs.max(dim=1).values.cpu().numpy()

def conf_domain_shift_experiment(
    src,
    tgts,
    val_ratio=0.2,
    epochs=50,
    calibrate=False,
    device="cpu",
    seed=0
):
    np.random.seed(seed)
    torch.manual_seed(seed)

    num_classes = int(src.labels.max().item() + 1)

    # split source
    X_tr, y_tr, X_val, y_val = train_val_split(
        src.features, src.labels,
        val_ratio=val_ratio,
        seed=seed
    )

    print(f"\nTraining classifier on {src.name} (train split)")
    model = train_classifier(
        X_tr, y_tr,
        num_classes,
        epochs=epochs,
        device=device
    )

    scaler = calibrate_temperature(
        model,
        X_val,
        y_val,
        device=device
        ) if calibrate else None
    
    # val confidence
    q_source = compute_confidence(model, X_val, scaler, device)
    mean_qs = q_source.mean()

    acc_val = compute_accuracy(model, X_val, y_val, device)

    results = {}
                 
    for d in tgts:

        # target confidence
        q_target = compute_confidence(model, d.features, scaler, device)
        mean_qt = q_target.mean()

        acc_tgt = compute_accuracy(model, d.features, d.labels, device)

        # confidence shift
        conf = mean_qs - mean_qt
        perf_gap = acc_val - acc_tgt

        results[d.name] = {
            "mean_q_source": mean_qs,
            "mean_q_target": mean_qt,
            "CONF": conf,
            "ACC_VAL": acc_val,
            "ACC_TGT": acc_tgt,
            "PERF_GAP": perf_gap
        }

        print(
            f"{src.name} → {d.name} | "
            f"q_s(val)={mean_qs:.4f} | "
            f"q_t={mean_qt:.4f} | "
            f"CONF={conf:.4f}\n"
            f"acc_val={acc_val:.4f} | "
            f"acc_tgt={acc_tgt:.4f} | "
            f"PERF_GAP={perf_gap:.4f}"
        )

    return results

#%% LODO
import os
from utils import DomainData

data_dir = 'features/Conch/ProstateHist'
target_domain = "env_3"
concat_sources = True

entries = [e for e in os.scandir(data_dir) if e.name.endswith('.pt')]
entries = sorted(entries, key=lambda e: e.name)
all_loaded = [torch.load(e.path) for e in entries]
datasets = [DomainData(**d) for d in all_loaded]

tgt = [d for d in datasets if d.domain == target_domain]

if concat_sources:
    sources = [d for d in datasets if d.domain != target_domain]
    src = DomainData.ConcatDataset(sources)

    results = conf_domain_shift_experiment(
        src=src,
        tgts=tgt,
        epochs=10,
        calibrate=True,
        device="cuda",
        val_ratio=0.3
    )
