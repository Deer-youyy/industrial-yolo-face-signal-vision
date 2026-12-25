"""Typed domain models shared across core inference, desktop UI, web API, and tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class FaceResult:
    track_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    det_score: float
    landmarks: List[Tuple[float, float]]
    quality_ok: bool
    quality_reason: str
    quality_score: float
    status: str  # "KNOWN" | "UNKNOWN" | "PENDING" | "LOW_QUALITY" | "SPOOF"
    employee_id: Optional[str] = None
    employee_name: Optional[str] = None
    department: Optional[str] = None
    similarity: float = 0.0
    margin: float = 0.0
    liveness_score: Optional[float] = None
    from_cache: bool = False


@dataclass
class TrafficLightResult:
    track_id: int
    bbox: Tuple[int, int, int, int]
    det_score: float
    raw_state: str          # RED, YELLOW, GREEN, LEFT_GREEN, OFF, UNKNOWN
    confirmed_state: str    # Hysteresis debounced state (Fail-Safe UNKNOWN on occlusion)
    cls_score: float
    halo_verified: bool
    source_tag: str = "yolo+halo"


@dataclass
class LampChannelStatus:
    color: str              # RED, YELLOW, GREEN, BLUE, WHITE
    is_on_raw: Optional[bool]
    probability: float
    state: str              # OFF, STEADY_ON, BLINK_SLOW, BLINK_FAST, UNKNOWN
    blink_hz: float
    duty_cycle: float


@dataclass
class StackLightResult:
    machine_id: str
    machine_name: str
    bbox: Tuple[int, int, int, int]
    occluded: bool
    channels: Dict[str, LampChannelStatus]
    summary_label: str      # e.g. "RED:STEADY_ON + YELLOW:BLINK_SLOW(1.0Hz)" or "UNKNOWN(OCCLUDED)"


@dataclass
class CameraHealth:
    ok: bool
    code: str               # "OK" | "BLACK_FRAME" | "OVEREXPOSED" | "BLURRY_OCCLUDED" | "FROZEN" | "OFFLINE"
    mean_luma: float
    blur_var: float
    message: str


@dataclass
class FrameTelemetry:
    timestamp: float
    frame_index: int
    fps: float
    total_ms: float
    face_ms: float
    signal_ms: float
    cpu_percent: float
    ram_percent: float
    device: str
    mode: str
    source: str


@dataclass
class PipelineResult:
    telemetry: FrameTelemetry
    camera_health: CameraHealth
    faces: List[FaceResult] = field(default_factory=list)
    traffic_lights: List[TrafficLightResult] = field(default_factory=list)
    stack_lights: List[StackLightResult] = field(default_factory=list)
    timeline_snapshot: Dict[str, List[Tuple[float, Optional[int]]]] = field(default_factory=dict)
    alerts: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
