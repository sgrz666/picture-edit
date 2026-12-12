"""Unified Native RL backend protocol decoupling RL math from runtime versions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class PreparedCondition:
    """Immutable, shareable per-task condition bundle without Target RGB/latent."""

    key: tuple[str, int]
    pair_id: str
    profile: str
    scene_kind: str
    sample: dict[str, Any]
    batch: dict[str, Any]
    pair: dict[str, Any]
    options: Any
    base_options: Any
    poselink_strength: float
    condition_fingerprint: str
    control_config_fingerprint: str
    person_binding: tuple[Any, ...]
    hand_condition: Any = None
    hand_hashes: tuple[str, ...] = ()
    hand_support: Any = None
    hand_strength: float = 0.0
    hand_condition_identity: dict[str, Any] | None = None
    faceid_condition: Any = None
    faceid_strength: float = 0.0
    faceid_cache_identity: dict[str, Any] | None = None
    control_config: Any = None


@runtime_checkable
class NativeRLBackendProtocol(Protocol):
    """Unified interface for V6.2, V7, and V9.1/V9.1.1 Native RL backends."""

    device: Any
    config: Any
    runtime: Any
    pipe: Any

    def load_policy(self, checkpoint_ref: dict[str, Any] | None = None, *, saved: dict[str, Any] | None = None) -> Any:
        """Load and install the pinned Native checkpoint on the frozen Qwen backbone."""

    def prepare_condition(self, source: str, index: int, route: Any) -> PreparedCondition:
        """Build an immutable, target-RGB-free task condition for rollout/replay/eval."""

    def generate(
        self,
        condition: PreparedCondition,
        *,
        seed: int,
        steps: int,
        stochastic: bool = False,
        sde_step: int | None = None,
        noise_level: float = 0.7,
        observer: Any = None,
        report: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        """Run ODE or Flow-SDE generation using the unified execution path."""

    def predict_velocity(
        self,
        condition: PreparedCondition,
        latent: Any,
        timestep: float,
        *,
        observer: Any = None,
    ) -> Any:
        """Predict velocity at a specific latent state and model timestep."""

    def parameter_catalog(self) -> Any:
        """Return parameter catalog mapping parameters to structural branches."""

    def build_reference(self, active_parameters: list[Any] | tuple[Any, ...], *, storage_device: Any = None) -> Any:
        """Build a frozen SFT reference policy over the active parameter set."""

    def checkpoint_payload(self, *, metadata: dict[str, Any]) -> dict[str, Any]:
        """Serialize strict runtime weights and provenance metadata."""

    def restore_checkpoint(self, payload: dict[str, Any]) -> None:
        """Strictly restore runtime state from a checkpoint payload."""
