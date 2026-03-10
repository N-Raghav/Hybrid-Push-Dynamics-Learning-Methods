import torch
import torch.nn as nn
from typing import Dict, Any, List
import numpy as np
from tqdm import tqdm

from .physics import PushPhysics


class NNModel(nn.Module):
    """Base neural network architecture"""

    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int]):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU()])
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.layers = nn.Sequential(*layers)
        self.criterion = nn.MSELoss()

    # TODO: Implement forward function
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
    # TODO: Implement loss function
    def loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.criterion(predictions, targets)
    # TODO: Implement accuracy function
    def accuracy(self, predictions: torch.Tensor, targets: torch.Tensor) -> dict:
        with torch.no_grad():
            pos_error = torch.norm(predictions[:, :2] - targets[:, :2], dim=1).mean()

            angle_diff = predictions[:, 2] - targets[:, 2]
            angle_error = torch.abs(
                torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
            ).mean()

        return {
            "position_error": pos_error.item(),
            "angle_error_rad": angle_error.item(),
        }


class NNPhysicsModel(NNModel):
    """Neural network with physics knowledge"""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int],
        physics: PushPhysics,
    ):
        super().__init__(input_dim + output_dim, output_dim, hidden_dims)
        self.physics = physics
        self.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        physics_output = self.physics.compute_motion(x)
        combined_input = torch.cat([x, physics_output], dim=1)
        return self.layers(combined_input)


class PushPlanner:
    """High-level push planning and training"""

    def __init__(
        self, model_config: Dict[str, Any], physics_sampling_config: Dict[str, Any]
    ):
        self.model_config = model_config
        self.physics_sampling_config = physics_sampling_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # TODO: Initialize models
        # TODO: Move models to device
        # TODO: Setup optimizers

    # TODO: Implement optimize_push function
    # TODO: Implement plan_push function
    # TODO: Implement train_epoch function


class PushNetFactory:
    """Factory for creating different types of push networks"""

    @staticmethod
    def create(config: Dict[str, Any]) -> nn.Module:
        network_config = config["network"]
        physics_config = config["physics"]
        model_type = network_config["type"]
        hidden_dims = network_config["hidden_dims"]

        if model_type == "NNModel":
            return NNModel(
                network_config["input_dim"], network_config["task_dim"], hidden_dims
            )
        elif model_type == "PhysicsModel":
            return PushPhysics.from_config(physics_config)
        else:
            physics = PushPhysics.from_config(physics_config)
            return NNPhysicsModel(
                network_config["input_dim"],
                network_config["task_dim"],
                hidden_dims,
                physics,
            )

    # TODO: Expand factory as needed
