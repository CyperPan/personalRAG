from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from uuid import uuid4


class SignalStrength(Enum):
    STRONG = "strong"
    MEDIUM = "medium"
    WEAK = "weak"


class SignalDirection(Enum):
    KNOWS = "knows"
    DOESNT_KNOW = "doesnt_know"


# Maps signal strength to evidence weight for Bayesian update
SIGNAL_WEIGHT = {
    SignalStrength.STRONG: 3.0,
    SignalStrength.MEDIUM: 1.5,
    SignalStrength.WEAK: 0.5,
}


@dataclass
class ObservationEvent:
    user_id: str
    node_ids: list[str]
    signal_strength: SignalStrength
    signal_direction: SignalDirection
    evidence_type: str  # "user_corrects_ai", "asks_basic_question", etc.
    raw_excerpt: str = ""
    confidence_modifier: float = 1.0  # 0-1, observer's confidence
    event_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
