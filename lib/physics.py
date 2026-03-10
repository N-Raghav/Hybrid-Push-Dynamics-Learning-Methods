import torch
import numpy as np
from typing import Dict, Any


class PushPhysics:
    """Physics engine for push interactions"""

    def __init__(
        self, mass: float = 0.1, size: float = 0.1, inertia_factor: float = 1 / 12,
        alpha_scale: float = 0.064
    ):
        # Object properties
        self.mass = float(mass)
        self.size = float(size)
        self.inertia_factor = float(inertia_factor)
        self.inertia = self.inertia_factor * self.mass * (self.size**2)
        self.alpha_scale = float(alpha_scale)

        # Default simulation parameters
        self._push_duration = 3.0
        self._simulation_steps = 100

    @classmethod
    def from_config(cls, physics_config: Dict[str, Any]) -> "PushPhysics":
        """Create PushPhysics instance from config dictionary"""
        # TODO: Extract object properties from config

        instance = cls(
            mass=physics_config.get("mass", 0.1),
            size=physics_config.get("size", 0.1),
            inertia_factor=physics_config.get("inertia_factor", 1 / 12),
            alpha_scale=physics_config.get("alpha_scale", 0.064),
        )

        # TODO: Set simulation parameters

        instance._push_duration = physics_config.get("push_duration", 3.0)
        instance._simulation_steps = physics_config.get("simulation_steps", 100)

        return instance

    def compute_motion(
        self, push_params: torch.Tensor, duration: float = None, steps: int = None
    ) -> torch.Tensor:
        """
        Compute object motion given push parameters

        Args:
            push_params: [batch_size, 3] tensor of [rotation, side, distance]
            duration: Duration of push in seconds (optional)
            steps: Number of simulation steps (optional)

        Returns:
            [batch_size, 3] tensor of [x, y, theta] final states
        """
        # TODO: Define motion duration and steps

        # TODO: Extract push parameters (rotation, side, distance)

        rotation = push_params[:, 0].to("cpu")  
        side = push_params[:, 1].to("cpu")
        distance = push_params[:, 2].to("cpu")

        # TODO: Compute velocity profile
        time_steps = torch.linspace(0, self._push_duration, self._simulation_steps)
        # shape: [T]
        v_base = 0.5 * torch.sin(2*torch.pi * time_steps / self._push_duration - torch.pi / 2) + 0.5
        # scale per sample: [N, T] = [T] * [N,1]
        v_prof = v_base.unsqueeze(0) * (2 * distance / self._push_duration).unsqueeze(1)

        # TODO: Initialize states (x, y, theta)
        batch_size = push_params.shape[0]
        x = torch.zeros(batch_size, self._simulation_steps)
        y = torch.zeros(batch_size, self._simulation_steps)
        theta = torch.zeros(batch_size, self._simulation_steps)
        theta_dot = torch.zeros(batch_size, self._simulation_steps)

        # Compute velocity at t=0 for initial xdot/ydot (x[:,0] and y[:,0] stay 0)
        dt = time_steps[1] - time_steps[0]

        # TODO: Loop through simulation steps to update states
        for t in range(1, self._simulation_steps):
            dv = (v_prof[:, t] - v_prof[:, t-1]) / dt
            tau = self.mass * dv * side

            alpha = self.alpha_scale * tau / self.inertia
            theta_dot[:, t] = theta_dot[:, t-1] + alpha * dt
            theta[:, t] = theta[:, t-1] + theta_dot[:, t] * dt

            xdot = -v_prof[:, t] * torch.cos(theta[:, t])
            ydot = -v_prof[:, t] * torch.sin(theta[:, t])

            x[:, t] = x[:, t-1] + xdot * dt
            y[:, t] = y[:, t-1] + ydot * dt
            

        # TODO: Transform local frame motion to global frame
        # Get final local states
        x_final = x[:, -1]
        y_final = y[:, -1]
        theta_local_final = theta[:, -1]

        # Calculate final global positions and angles
        x_global = x_final * torch.cos(rotation) - y_final * torch.sin(rotation)
        y_global = x_final * torch.sin(rotation) + y_final * torch.cos(rotation)
        # theta_local_final is the delta angle (starts from 0), not an absolute angle
        delta_theta = theta_local_final

        return torch.stack([x_global, y_global, delta_theta], dim=1).to(push_params.device)
