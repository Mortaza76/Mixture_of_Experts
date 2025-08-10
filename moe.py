import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# Define one expert (agent)
class Expert(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),  # increased hidden size for complexity
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )
    def forward(self, x):
        return self.net(x)

# Gating network outputs weights over experts
class GatingNetwork(nn.Module):
    def __init__(self, input_dim, num_experts):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),  # increased hidden size for complexity
            nn.ReLU(),
            nn.Linear(32, num_experts),
            nn.Softmax(dim=1)  # outputs weights that sum to 1
        )
    def forward(self, x):
        return self.net(x)

# Mixture of Experts model
class MixtureOfExperts(nn.Module):
    def __init__(self, input_dim, output_dim, num_experts=3):
        super().__init__()
        self.experts = nn.ModuleList([Expert(input_dim, output_dim) for _ in range(num_experts)])
        self.gating = GatingNetwork(input_dim, num_experts)
    
    def forward(self, x):
        gate_weights = self.gating(x)              # (batch_size, num_experts)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # (batch_size, num_experts, output_dim)
        output = torch.bmm(gate_weights.unsqueeze(1), expert_outputs).squeeze(1)    # (batch_size, output_dim)
        return output, gate_weights

# More complex target function: y = sin(2x) + 0.5x
def get_data(num_samples=1000):
    X = torch.randn(num_samples, 1) * 3  # scale inputs to cover wider range
    y = torch.sin(2 * X) + 0.5 * X
    return X, y

def train():
    input_dim = 1
    output_dim = 1
    model = MixtureOfExperts(input_dim, output_dim, num_experts=3)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    X_train, y_train = get_data()

    for epoch in range(200):  # more epochs for complex function
        model.train()
        optimizer.zero_grad()
        outputs, _ = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"Epoch {epoch} - Loss: {loss.item():.4f}")

    # Test the model on some inputs
    model.eval()
    test_inputs = torch.tensor([[-4.0], [0.0], [2.0], [5.0]])
    preds, gate_weights = model(test_inputs)
    for i, x in enumerate(test_inputs):
        print(f"x={x.item():.2f} -> pred={preds[i].item():.2f}, gate weights={gate_weights[i].tolist()}")

    return model

def visualize(model):
    model.eval()
    x_vals = torch.linspace(-6, 6, 300).unsqueeze(1)  # wider input range

    with torch.no_grad():
        gate_weights = model.gating(x_vals).cpu().numpy()
        expert_outputs = torch.stack([expert(x_vals) for expert in model.experts], dim=1).cpu().numpy()
        mixture_outputs = np.sum(gate_weights * expert_outputs.squeeze(-1), axis=1)

    true_y = np.sin(2 * x_vals.numpy().squeeze()) + 0.5 * x_vals.numpy().squeeze()

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    for i in range(gate_weights.shape[1]):
        plt.plot(x_vals.numpy(), gate_weights[:, i], label=f'Expert {i+1} Gate Weight')
    plt.title("Gating Network Weights")
    plt.xlabel("Input x")
    plt.ylabel("Weight")
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    for i in range(expert_outputs.shape[1]):
        plt.plot(x_vals.numpy(), expert_outputs[:, i, 0], linestyle='--', label=f'Expert {i+1} Output')
    plt.plot(x_vals.numpy(), mixture_outputs, color='black', linewidth=2, label="Mixture Output")
    plt.plot(x_vals.numpy(), true_y, color='red', linestyle=':', linewidth=2, label="True Function y=sin(2x) + 0.5x")
    plt.title("Expert Outputs and Mixture Output vs True Function")
    plt.xlabel("Input x")
    plt.ylabel("Output y")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("moe_visualization_complex.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    model = train()
    visualize(model)