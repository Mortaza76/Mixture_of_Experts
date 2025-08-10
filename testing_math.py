import torch
import matplotlib.pyplot as plt
import numpy as np
from main1 import MixtureOfExperts, true_function  # import true_function exactly from your training code

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def test_and_visualize(model, test_inputs):
    model.eval()
    with torch.no_grad():
        preds, gates = model(test_inputs)

    preds_np = preds.cpu().numpy()
    gates_np = gates.cpu().numpy()
    inputs_np = test_inputs.cpu().numpy()
    true_vals = true_function(test_inputs).cpu().numpy()

    print("\n--- Test Results ---")
    for i, x in enumerate(inputs_np):
        print(f"Input: {x[0]:.3f} | Predicted: {preds_np[i][0]:.3f} | True: {true_vals[i][0]:.3f} | Gate weights: {gates_np[i]}")

    plt.figure(figsize=(8, 6))
    plt.scatter(inputs_np, true_vals, color='green', label="True Values", marker='o')
    plt.scatter(inputs_np, preds_np, color='blue', label="Predictions", marker='x')

    # Plot the true function curve for visualization
    x_line = torch.linspace(float(inputs_np.min()), float(inputs_np.max()), 200).unsqueeze(1)
    y_line = true_function(x_line).cpu().numpy()
    plt.plot(x_line.numpy(), y_line, color='red', linestyle='-', label="True Function")

    plt.title("Mixture of Experts Predictions vs True Values")
    plt.xlabel("Input x")
    plt.ylabel("Output y")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    # Load model
    model = MixtureOfExperts(input_dim=1, output_dim=1, num_experts=5).to(device)
    model.load_state_dict(torch.load("best_moe_model.pth", map_location=device))

    # Prepare test inputs (tensor shape must be (N,1))
    test_points = torch.tensor([[-4.0], [-1.5], [0.0], [1.2], [2.5], [4.0]], dtype=torch.float32).to(device)

    # Run test and visualize
    test_and_visualize(model, test_points)