Mixture of Experts (MoE) Implementation
Table of Contents

Introduction
Code Overview
Implementation Details
Visualizations Explained
Training Process
Evaluation Metrics
How to Use
Results and Interpretation
Extensions and Modifications
Introduction

This repository contains a PyTorch implementation of a Mixture of Experts (MoE) model, a machine learning architecture that combines the predictions of multiple "expert" networks through a learned gating mechanism. The key idea is that different experts can specialize in different regions of the input space, while the gating network learns to assign appropriate weights to each expert's prediction based on the input.

The implementation demonstrates how MoE can effectively model complex, piecewise functions by:

Using multiple expert networks with different specializations
Learning an attention-based gating mechanism
Incorporating techniques like layer normalization and dropout
Implementing entropy regularization for better expert specialization
Code Overview

The repository consists of several key files:

main1.py: The primary implementation with:
Expert network definition
Attention-based gating network
Full MoE model
Training and evaluation routines
Visualization functions
moe.py: A simpler MoE implementation for comparison
testing_math.py: Script for testing and visualizing the trained model
moe_math_visualization.png: Output visualization from main1.py
moe_visualization_complex.png: Output visualization from moe.py
Implementation Details

Expert Network

The Expert class in main1.py is a deep fully connected network with:

Two hidden layers (128 and 64 units by default)
Layer normalization after each hidden layer
ReLU activation functions
Dropout for regularization
python
class Expert(nn.Module):
    def __init__(self, input_dim=1, output_dim=1, hidden_dims=(128, 64), dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            # ... more layers ...
        )
Attention-Based Gating Network

The AttentionGatingNetwork implements a learned attention mechanism:

Projects inputs to a query vector
Maintains learned key vectors for each expert
Computes attention weights using scaled dot-product attention
Includes temperature parameter for controlling softmax sharpness
python
class AttentionGatingNetwork(nn.Module):
    def __init__(self, input_dim=1, num_experts=5, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        self.query = nn.Linear(input_dim, 32)
        self.keys = nn.Parameter(torch.randn(num_experts, 32))
Mixture of Experts Model

The MixtureOfExperts class combines:

A set of expert networks
The gating network
Implements the weighted combination of expert predictions
python
class MixtureOfExperts(nn.Module):
    def forward(self, x):
        gate_weights = self.gating(x)  # Get weights
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        output = torch.bmm(gate_weights.unsqueeze(1), expert_outputs).squeeze(1)
        return output, gate_weights
Visualizations Explained

moe_math_visualization.png

This visualization from main1.py shows two plots:

Top Plot: True Function vs Prediction
Red line: The true piecewise function being modeled
Black line: The MoE model's predictions
Shows how well the model approximates the complex, discontinuous function
Bottom Plot: Gating Network Weights
Shows how the gating network assigns weights to each expert across the input range
Each colored line represents one expert's weight
Demonstrates how different experts specialize in different regions:
Some experts activate for negative inputs
Others specialize in the linear or logarithmic regions
Different experts handle the cubic region (x > 3)
moe_visualization_complex.png

This visualization from moe.py shows:

Top Plot: Gating Network Weights
Shows how three experts are weighted across inputs
Demonstrates clear specialization patterns
Bottom Plot: Expert Outputs and Mixture
Dashed lines: Individual expert outputs
Black line: Combined MoE output
Red dotted line: True function (sin(2x) + 0.5x)
Shows how experts learn different aspects of the function
Training Process

The training in main1.py includes several sophisticated techniques:

Annealing Schedule:
Temperature starts high (5.0) and decreases to 0.5
Entropy regularization starts strong (λ=0.05) and weakens (λ=0.005)
Optimization:
Adam optimizer with weight decay (L2 regularization)
Gradient clipping (max norm = 1.0)
Learning rate reduction on plateau
Regularization:
Entropy penalty encourages expert specialization
Dropout in expert networks
Layer normalization for stable training
Early Stopping:
Stops training if validation loss doesn't improve for 40 epochs
Evaluation Metrics

The model is evaluated using:

Mean Squared Error (MSE): Primary loss function
Mean Absolute Error (MAE): More interpretable error metric
R² Score: Measures proportion of variance explained
Example output:

text
Final Evaluation -> MSE: 0.001234, MAE: 0.028765, R2: 0.998765
How to Use

Training the Model:
bash
python main1.py
Testing the Model:
bash
python testing_math.py
Key Parameters to Adjust:
Number of experts (num_experts)
Expert network architecture (hidden_dims)
Temperature schedule (temperature_start, temperature_end)
Entropy regularization strength (entropy_lambda_start, entropy_lambda_end)
Results and Interpretation

The model successfully learns to:

Decompose complex functions into simpler sub-tasks
Assign experts to appropriate regions via the gating network
Combine expert predictions smoothly
The visualizations show:

Clear specialization of experts to different input regions
Smooth transitions between regions
Accurate approximation of both smooth and discontinuous regions
Extensions and Modifications

Potential improvements:

Dynamic Expert Count: Vary number of experts based on input complexity
Hierarchical MoE: Add multiple levels of gating
Sparse Gating: Only activate top-k experts for efficiency
Different Architectures: Use CNNs or RNNs as experts for different data types
To modify the target function, edit the true_function in main1.py:

python
def true_function(x: torch.Tensor) -> torch.Tensor:
    # Modify this to implement your desired function
    y = torch.where(x < -2, torch.sin(x), y)
    # ... more conditions ...
    return y
This implementation provides a flexible framework for experimenting with mixture of experts architectures on both simple and complex regression tasks.
