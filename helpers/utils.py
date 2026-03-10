import os
import torch
import numpy as np
from typing import Tuple
from torch.utils.data import TensorDataset, DataLoader


def load_data(config) -> Tuple[np.ndarray, np.ndarray]:
    """Load training data from files based on configuration"""
    base_path = config.data["base_path"]
    x_path = os.path.join(base_path, config.data["train_x"])
    y_path = os.path.join(base_path, config.data["train_y"])

    x_data = np.load(x_path)
    y_data = np.load(y_path)
    return x_data, y_data


def prepare_dataloader(
    x_data: np.ndarray, y_data: np.ndarray, config
) -> torch.utils.data.DataLoader:
    """Prepare DataLoader from numpy arrays using configuration"""
    x_tensor = torch.FloatTensor(x_data)
    y_tensor = torch.FloatTensor(y_data)
    dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(
        dataset, batch_size=config.data["batch_size"], shuffle=config.data["shuffle"]
    )


def prepare_dataloaders(
    x_data: np.ndarray, y_data: np.ndarray, config, val_split: float = 0.2
) -> Tuple[DataLoader, DataLoader]:
    """Prepare train and validation DataLoaders with a split"""
    split = int(len(x_data) * (1 - val_split))

    x_train, x_val = x_data[:split], x_data[split:]
    y_train, y_val = y_data[:split], y_data[split:]

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(x_train), torch.FloatTensor(y_train)),
        batch_size=config.data["batch_size"],
        shuffle=config.data["shuffle"],
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(x_val), torch.FloatTensor(y_val)),
        batch_size=config.data["batch_size"],
        shuffle=False,
    )
    return train_loader, val_loader


def prepare_dataloaders_split(
    x_data: np.ndarray,
    y_data: np.ndarray,
    config,
    val_split: float = 0.15,
    test_split: float = 0.15,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Prepare train, validation, and test DataLoaders.

    Data is split sequentially (no shuffle before splitting to keep
    reproducibility).  The proportions are:
        train : val : test  ≈  (1 - val_split - test_split) : val_split : test_split
    """
    n = len(x_data)
    n_test = int(n * test_split)
    n_val  = int(n * val_split)
    n_train = n - n_val - n_test

    x_train = x_data[:n_train]
    y_train = y_data[:n_train]

    x_val = x_data[n_train : n_train + n_val]
    y_val = y_data[n_train : n_train + n_val]

    x_test = x_data[n_train + n_val :]
    y_test = y_data[n_train + n_val :]

    batch = config.data["batch_size"]

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(x_train), torch.FloatTensor(y_train)),
        batch_size=batch,
        shuffle=config.data["shuffle"],
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(x_val), torch.FloatTensor(y_val)),
        batch_size=batch,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(x_test), torch.FloatTensor(y_test)),
        batch_size=batch,
        shuffle=False,
    )
    return train_loader, val_loader, test_loader


def evaluate_planner(
    planner, dataloader: torch.utils.data.DataLoader, device: torch.device
) -> Tuple[float, float]:
    """Evaluate both forward and backward models"""
    planner.forward_model.eval()
    total_forward_loss = 0
    total_samples = 0

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)

            # Forward model evaluation
            y_pred = planner.forward_model(x_batch)
            forward_loss = planner.forward_model.loss(y_pred, y_batch)

            batch_size = x_batch.size(0)
            total_forward_loss += forward_loss.item() * batch_size
            total_samples += batch_size

    avg_forward_loss = total_forward_loss / total_samples

    return avg_forward_loss


def save_checkpoint(
    planner, epoch: int, forward_loss: float, backward_loss: float, config
) -> None:
    """Save model checkpoint"""
    os.makedirs(config.training["checkpoint_dir"], exist_ok=True)
    checkpoint_path = os.path.join(
        config.training["checkpoint_dir"], f"model_epoch_{epoch}.pth"
    )

    torch.save(
        {
            "epoch": epoch,
            "forward_model_state_dict": planner.forward_model.state_dict(),
            "forward_optimizer_state_dict": planner.forward_optimizer.state_dict(),
            "forward_loss": forward_loss,
        },
        checkpoint_path,
    )


def load_checkpoint(planner, checkpoint_path: str) -> Tuple[int, float, float]:
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path)
    planner.forward_model.load_state_dict(checkpoint["forward_model_state_dict"])
    planner.forward_optimizer.load_state_dict(
        checkpoint["forward_optimizer_state_dict"]
    )
    return checkpoint["epoch"], checkpoint["forward_loss"], checkpoint["backward_loss"]