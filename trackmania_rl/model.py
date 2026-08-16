"""Small randomly initialized CNN and Apple Silicon device selection."""

from __future__ import annotations

import logging

import gymnasium as gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


LOGGER = logging.getLogger(__name__)


def select_device(requested: str = "auto") -> str:
    if requested not in ("auto", "mps", "cpu"):
        raise ValueError("device must be auto, mps, or cpu")
    mps_available = bool(torch.backends.mps.is_available())
    if requested == "cpu":
        selected = "cpu"
    elif mps_available:
        selected = "mps"
    else:
        selected = "cpu"
        if requested == "mps":
            LOGGER.warning("MPS requested but unavailable; falling back to CPU")
    LOGGER.info("Selected PyTorch device: %s (MPS available: %s)", selected, mps_available)
    return selected


class SmallTrackmaniaCNN(BaseFeaturesExtractor):
    """Three-layer CNN with no pretrained components."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        features_dim: int = 256,
        conv_channels: list[int] | tuple[int, ...] = (16, 32, 32),
    ) -> None:
        super().__init__(observation_space, features_dim)
        if len(conv_channels) != 3:
            raise ValueError("conv_channels must contain exactly three values")
        input_channels = observation_space.shape[0]
        self.cnn = torch.nn.Sequential(
            torch.nn.Conv2d(input_channels, conv_channels[0], 8, stride=4),
            torch.nn.ReLU(),
            torch.nn.Conv2d(conv_channels[0], conv_channels[1], 4, stride=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(conv_channels[1], conv_channels[2], 3, stride=1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
        )
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float() / 255.0
            flattened = int(self.cnn(sample).shape[1])
        self.projection = torch.nn.Sequential(
            torch.nn.Linear(flattened, features_dim),
            torch.nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.projection(self.cnn(observations))


def count_trainable_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
