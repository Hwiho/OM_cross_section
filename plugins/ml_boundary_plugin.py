from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from core.models import BoundarySpline


class MLBoundaryPlugin(ABC):
    """Phase 3 optional ML boundary regression / FPN plugin interface.

    The core application runs with zero PyTorch/ONNX dependency.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def predict_boundaries(
        self,
        img_bgr: np.ndarray,
        um_per_px: float,
        preset_id: str,
    ) -> List[BoundarySpline]:
        raise NotImplementedError


class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: List[MLBoundaryPlugin] = []

    def register(self, plugin: MLBoundaryPlugin) -> None:
        self._plugins.append(plugin)

    def available_plugins(self) -> List[MLBoundaryPlugin]:
        return [p for p in self._plugins if p.is_available()]

    def get_by_name(self, name: str) -> Optional[MLBoundaryPlugin]:
        for p in self._plugins:
            if p.name == name and p.is_available():
                return p
        return None


PLUGIN_REGISTRY = PluginRegistry()
