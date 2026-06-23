from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .utils import FIGURES_DIR, METRICS_DIR, MODELS_DIR, get_device, plot_confusion_matrix, plot_history, save_json


class CustomMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(0.15)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.dropout(x)
        x = self.relu2(self.fc2(x))
        return self.fc3(x)


def build_sequential_mlp(input_dim, hidden_dim=64, output_dim=2):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.ReLU(),
        nn.Linear(hidden_dim // 2, output_dim),
    )


def initialize_model(model, strategy):
    for module in model.modules():
        if isinstance(module, nn.Linear):
            if strategy == "gaussian":
                nn.init.normal_(module.weight, mean=0.0, std=0.05)
                nn.init.zeros_(module.bias)
            elif strategy == "constant":
                nn.init.constant_(module.weight, 0.01)
                nn.init.zeros_(module.bias)
            elif strategy == "xavier":
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            else:
                raise ValueError(f"Strategie inconnue: {strategy}")


def load_tabular_data(batch_size=32):
    data = load_breast_cancer()
    x = data.data.astype(np.float32)
    y = data.target.astype(np.int64)

    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=42, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)

    train_loader = DataLoader(TensorDataset(torch.tensor(x_train), torch.tensor(y_train)), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(x_val), torch.tensor(y_val)), batch_size=batch_size)
    test_loader = DataLoader(TensorDataset(torch.tensor(x_test), torch.tensor(y_test)), batch_size=batch_size)
    return train_loader, val_loader, test_loader, x.shape[1], list(data.target_names)


def train_classifier(model, train_loader, val_loader, device, epochs=25, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": []}
    best_state = None
    best_val_loss = float("inf")

    model.to(device)
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x_batch.size(0)
        history["train_loss"].append(total_loss / len(train_loader.dataset))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                loss = criterion(model(x_batch), y_batch)
                val_loss += loss.item() * x_batch.size(0)
        val_loss /= len(val_loader.dataset)
        history["val_loss"].append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return history


def evaluate_classifier(model, data_loader, device):
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for x_batch, y_batch in data_loader:
            logits = model(x_batch.to(device))
            predictions.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            targets.extend(y_batch.numpy().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        targets, predictions, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(targets, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion_matrix(targets, predictions),
    }


def inspect_parameters(model):
    named = {
        name: {"shape": list(param.shape), "requires_grad": param.requires_grad}
        for name, param in model.named_parameters()
    }
    state = {name: list(value.shape) for name, value in model.state_dict().items()}
    return {"named_parameters": named, "state_dict_shapes": state}


def run_part1():
    device = get_device()
    train_loader, val_loader, test_loader, input_dim, class_names = load_tabular_data()
    strategies = ["gaussian", "constant", "xavier"]
    rows = []
    best_model = None
    best_f1 = -1.0

    for model_type in ["sequential", "custom"]:
        for strategy in strategies:
            model = build_sequential_mlp(input_dim) if model_type == "sequential" else CustomMLP(input_dim)
            initialize_model(model, strategy)
            history = train_classifier(model, train_loader, val_loader, device)
            metrics = evaluate_classifier(model, test_loader, device)
            rows.append({
                "model": model_type,
                "initialization": strategy,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            })
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_model = model
                torch.save(model.state_dict(), MODELS_DIR / "best_mlp_breast_cancer.pt")
                plot_history(history, "Partie I - apprentissage MLP", FIGURES_DIR / "part1_mlp_history.png")
                plot_confusion_matrix(
                    metrics["confusion_matrix"],
                    class_names,
                    "Partie I - matrice de confusion MLP",
                    FIGURES_DIR / "part1_mlp_confusion.png",
                )

    reloaded = CustomMLP(input_dim) if isinstance(best_model, CustomMLP) else build_sequential_mlp(input_dim)
    reloaded.load_state_dict(torch.load(MODELS_DIR / "best_mlp_breast_cancer.pt", map_location=device))
    reloaded.to(device)

    pd.DataFrame(rows).to_csv(METRICS_DIR / "part1_mlp_results.csv", index=False)
    save_json(inspect_parameters(best_model), METRICS_DIR / "part1_parameter_inspection.json")
    save_json({"device": str(device), "best_f1": best_f1}, METRICS_DIR / "part1_summary.json")
    print(pd.DataFrame(rows))

