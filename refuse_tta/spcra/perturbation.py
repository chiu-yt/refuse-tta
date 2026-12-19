from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class AugmentationConfigurationError(ValueError):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail

    def __str__(self) -> str:
        return self.detail


class WorldOperator(Protocol):
    def sample(self, rng: np.random.Generator) -> NDArray[np.float64]: ...


@dataclass(frozen=True)
class FlipOperator:
    axis: str

    def sample(self, rng: np.random.Generator) -> NDArray[np.float64]:
        matrix = np.eye(4, dtype=np.float64)
        if bool(rng.choice([False, True], p=[.5, .5])):
            coordinate = 1 if self.axis == 'x' else 0
            matrix[coordinate, coordinate] = -1.
        return matrix


@dataclass(frozen=True)
class RotationOperator:
    minimum: float
    maximum: float

    def sample(self, rng: np.random.Generator) -> NDArray[np.float64]:
        angle = rng.uniform(self.minimum, self.maximum)
        cosine, sine = np.cos(angle), np.sin(angle)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = ((cosine, -sine, 0.), (sine, cosine, 0.), (0., 0., 1.))
        return matrix


@dataclass(frozen=True)
class ScalingOperator:
    minimum: float
    maximum: float

    def sample(self, rng: np.random.Generator) -> NDArray[np.float64]:
        matrix = np.eye(4, dtype=np.float64)
        if self.maximum - self.minimum >= 1e-3:
            matrix[:3, :3] *= rng.uniform(self.minimum, self.maximum)
        return matrix


@dataclass(frozen=True)
class TranslationOperator:
    standard_deviation: tuple[float, float, float]

    def sample(self, rng: np.random.Generator) -> NDArray[np.float64]:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, 3] = rng.normal(0., self.standard_deviation)
        return matrix


@dataclass(frozen=True)
class ViewSampler:
    point_count: int
    drop_rate: float
    operators: tuple[WorldOperator, ...]

    def __post_init__(self) -> None:
        if type(self.point_count) is not int or self.point_count < 0:
            raise AugmentationConfigurationError('point_count must be a nonnegative integer')
        if not np.isfinite(self.drop_rate):
            raise AugmentationConfigurationError('drop_rate must be finite')

    def __call__(
        self, drop_rng: np.random.Generator, geometry_rng: np.random.Generator,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        rate = float(np.clip(self.drop_rate, 0., .95))
        retained = np.flatnonzero(drop_rng.random(self.point_count) >= rate).astype(np.int64)
        if self.point_count and retained.size == 0:
            retained = np.array([0], dtype=np.int64)
        transform = np.eye(4, dtype=np.float64)
        for operator in self.operators:
            transform = operator.sample(geometry_rng) @ transform
        return retained, transform.astype(np.float32)
