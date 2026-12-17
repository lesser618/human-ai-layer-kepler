"""human-ai-layer: domain-agnostic Human-AI abstraction layer and ambient daemon."""

__version__ = "0.1.0"

from .kernel import CommonGroundCompactor
from .protocol import (
    AgencyLevel,
    AmbientEvent,
    CognitiveDelta,
    CommonGroundSnapshot,
    DeliveryChannel,
    IntentSignal,
    ModelRequest,
    ModelResponse,
    PrivacyTier,
)

__all__ = [
    "__version__",
    "AgencyLevel",
    "AmbientEvent",
    "CognitiveDelta",
    "CommonGroundCompactor",
    "CommonGroundSnapshot",
    "DeliveryChannel",
    "IntentSignal",
    "ModelRequest",
    "ModelResponse",
    "PrivacyTier",
]
