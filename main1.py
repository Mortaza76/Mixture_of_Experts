import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class Expert(nn.Module):
    """An Expert: deeper fully connected network with layer norm and dropout."""
    def __init__(self, input_dim: int = 1, output_dim: int = 1, hidden_dims: Tuple[int, int] = (128, 64), dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class AttentionGatingNetwork(nn.Module):
    def __init__(self, input_dim: int = 1, num_experts: int = 5, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
        self.query = nn.Linear(input_dim, 32)
        self.keys = nn.Parameter(torch.randn(num_experts, 32))
        self.values = nn.Parameter(torch.randn(num_experts, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.query(x)  # (batch, 32)
        attn_logits = torch.matmul(q, self.keys.T) / self.temperature  # (batch, num_experts)
        weights = torch.softmax(attn_logits, dim=1)
        return weights

class MixtureOfExperts(nn.Module):
    def __init__(self, num_experts: int = 5, input_dim: int = 1, output_dim: int = 1):
        super().__init__()
        self.experts = nn.ModuleList([Expert(input_dim=input_dim, output_dim=output_dim) for _ in range(num_experts)])
        self.gating = AttentionGatingNetwork(input_dim=input_dim, num_experts=num_experts)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gate_weights = self.gating(x)  # (batch, num_experts)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # (batch, num_experts, output_dim)
        output = torch.bmm(gate_weights.unsqueeze(1), expert_outputs).squeeze(1)  # weighted sum (batch, output_dim)
        return output, gate_weights

def true_function(x: torch.Tensor) -> torch.Tensor:
    x = x.squeeze()
    y = torch.zeros_like(x)
    y = torch.where(x < -2, torch.sin(x), y)
    y = torch.where((x >= -2) & (x < 0), x**2, y)
    y = torch.where((x >= 0) & (x < 1), torch.log(x + 1 + 1e-8), y)
    y = torch.where((x >= 1) & (x < 3), 2 * x + 1, y)
    y = torch.where(x >= 3, 0.5 * x**3 - x, y)
    return y.unsqueeze(1)

def get_data(num_samples: int = 2000) -> Tuple[torch.Tensor, torch.Tensor]:
    X = (torch.rand(num_samples, 1) * 10) - 5  # [-5,5]
    y = true_function(X)
    return X.to(device), y.to(device)

def entropy_penalty(weights: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    ent = -weights * torch.log(weights + epsilon)
    return ent.sum(dim=1).mean()

def train(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    batch_size: int = 64,
    epochs: int = 400,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    entropy_lambda_start: float = 0.05,
    entropy_lambda_end: float = 0.005,
    patience: int = 40,
    temperature_start: float = 5.0,
    temperature_end: float = 0.5,
) -> nn.Module:
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    best_val_loss = float('inf')
    trigger_times = 0

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "mps"))  # Use amp if on mps (Apple GPU)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        # Anneal temperature & entropy_lambda linearly
        model.gating.temperature = max(temperature_end, temperature_start - (epoch / epochs) * (temperature_start - temperature_end))
        entropy_lambda = max(entropy_lambda_end, entropy_lambda_start - (epoch / epochs) * (entropy_lambda_start - entropy_lambda_end))

        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=(device.type == "mps")):
                preds, gates = model(xb)
                loss = criterion(preds, yb)
                loss += entropy_lambda * entropy_penalty(gates)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * xb.size(0)

        avg_loss = total_loss / len(loader.dataset)

        model.eval()
        with torch.no_grad():
            val_preds, val_gates = model(X_val)
            val_loss = criterion(val_preds, y_val).item()
            val_mae = nn.L1Loss()(val_preds, y_val).item()
            ss_tot = torch.sum((y_val - y_val.mean())**2)
            ss_res = torch.sum((y_val - val_preds)**2)
            val_r2 = 1 - ss_res / ss_tot

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_loss:.6f} | Val Loss: {val_loss:.6f} | Val MAE: {val_mae:.6f} | Val R2: {val_r2:.6f} | Temp: {model.gating.temperature:.3f} | Entropy λ: {entropy_lambda:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            trigger_times = 0
            torch.save(model.state_dict(), "best_moe_model.pth")
        else:
            trigger_times += 1
            if trigger_times >= patience:
                print("Early stopping triggered.")
                break

    model.load_state_dict(torch.load("best_moe_model.pth"))
    return model

def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor):
    model.eval()
    with torch.no_grad():
        preds, gates = model(X)
        mse = nn.MSELoss()(preds, y).item()
        mae = nn.L1Loss()(preds, y).item()
        ss_tot = torch.sum((y - y.mean())**2)
        ss_res = torch.sum((y - preds)**2)
        r2 = 1 - ss_res / ss_tot
    print(f"Final Evaluation -> MSE: {mse:.6f}, MAE: {mae:.6f}, R2: {r2:.6f}")
    return preds.cpu(), gates.cpu()

def visualize(model: nn.Module, X: torch.Tensor, y_true: torch.Tensor):
    model.eval()
    with torch.no_grad():
        preds, gates = model(X)
        preds = preds.cpu().numpy()
        y_true = y_true.cpu().numpy()
        gates = gates.cpu().numpy()

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 1, 1)
    plt.plot(X.cpu(), y_true, label="True function", color="red", linewidth=2)
    plt.plot(X.cpu(), preds, label="Mixture Prediction", color="black", linewidth=2, alpha=0.7)
    plt.title("True Function vs Mixture of Experts Prediction")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    for i in range(gates.shape[1]):
        plt.plot(X.cpu(), gates[:, i], label=f"Expert {i+1}")
    plt.title("Gating Network Weights (Expert responsibilities)")
    plt.xlabel("Input x")
    plt.ylabel("Gate weight")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("moe_math_visualization.png", dpi=300)
    plt.show()

def main():
    X, y = get_data()
    val_size = int(0.2 * len(X))
    train_size = len(X) - val_size
    X_train, X_val = torch.split(X, [train_size, val_size])
    y_train, y_val = torch.split(y, [train_size, val_size])

    model = MixtureOfExperts(num_experts=5).to(device)

    model = train(
        model, X_train, y_train, X_val, y_val,
        batch_size=64,
        epochs=400,
        lr=1e-3,
        weight_decay=1e-5,
        entropy_lambda_start=0.05,
        entropy_lambda_end=0.005,
        patience=40,
        temperature_start=5.0,
        temperature_end=0.5
    )

    evaluate(model, X_val, y_val)

    X_vis = torch.linspace(-5, 5, 500).unsqueeze(1).to(device)
    y_vis = true_function(X_vis)
    visualize(model, X_vis, y_vis)

if __name__ == "__main__":
    main()