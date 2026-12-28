"""
Optional Industrial Output Bridge (Disabled by Default — Local-First Safe Design).
Encodes live PipelineResult into:
  1. Standard 16-bit Modbus Holding Register Map (40001..40008) with explicit Fail-Safe bitmasks
     (ready for zero-change Modbus TCP / OPC UA gateway attachment when deployed on modern PLCs).
  2. Structured JSON-Lines telemetry sink for SCADA / MES archival ingestion.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from vision_core.types import PipelineResult


# Canonical Holding Register Codes (16-bit unsigned, Fail-Safe = 0x8000 bit set)
FACE_CODE_NONE = 0
FACE_CODE_KNOWN = 1
FACE_CODE_PENDING = 2
FACE_CODE_UNKNOWN = 3
FACE_CODE_SPOOF = 4

TL_CODE_MAP = {
    "UNKNOWN": 0,
    "OFF": 1,
    "RED": 2,
    "YELLOW": 3,
    "GREEN": 4,
    "LEFT_RED": 5,
    "LEFT_GREEN": 6,
}

# Bitmask for each stack-light channel (3 bits per tier: bit0=ON, bit1=BLINK_SLOW, bit2=BLINK_FAST; bit15=FAIL_SAFE_UNKNOWN)
FAIL_SAFE_BIT = 0x8000


@dataclass
class IndustrialRegisterFrame:
    """Standardized 8-register industrial control snapshot."""
    reg_40001_health: int           # 1 = OK, 0 = CAMERA_ERR (Fail-Safe)
    reg_40002_face_status: int      # FACE_CODE_*
    reg_40003_face_count: int       # Active tracked faces
    reg_40004_traffic_state: int    # TL_CODE_MAP[*]
    reg_40005_stack_bitmask: int    # RED(bits 0-2), YELLOW(bits 3-5), GREEN(bits 6-8), UNKNOWN(bit 15)
    reg_40006_red_hz_x10: int       # RED blink Hz * 10 (fixed-point 0.1 Hz)
    reg_40007_yellow_hz_x10: int    # YELLOW blink Hz * 10
    reg_40008_latency_ms: int       # End-to-end processing latency (ms)

    def to_register_list(self) -> List[int]:
        return [
            self.reg_40001_health,
            self.reg_40002_face_status,
            self.reg_40003_face_count,
            self.reg_40004_traffic_state,
            self.reg_40005_stack_bitmask,
            self.reg_40006_red_hz_x10,
            self.reg_40007_yellow_hz_x10,
            self.reg_40008_latency_ms,
        ]


def _encode_channel_bits(state: str) -> int:
    if state == "STEADY_ON":
        return 0b001
    if state == "BLINK_SLOW":
        return 0b011
    if state == "BLINK_FAST":
        return 0b101
    return 0b000


def encode_industrial_registers(result: PipelineResult) -> IndustrialRegisterFrame:
    """Convert a live PipelineResult into a deterministic Fail-Safe 8-register Modbus frame."""
    health_ok = 1 if result.camera_health.ok else 0

    face_code = FACE_CODE_NONE
    if result.faces:
        statuses = {f.status for f in result.faces}
        if "SPOOF" in statuses:
            face_code = FACE_CODE_SPOOF
        elif "UNKNOWN" in statuses:
            face_code = FACE_CODE_UNKNOWN
        elif "KNOWN" in statuses:
            face_code = FACE_CODE_KNOWN
        elif "PENDING" in statuses:
            face_code = FACE_CODE_PENDING

    tl_code = 0
    if result.traffic_lights:
        tl_code = TL_CODE_MAP.get(result.traffic_lights[0].confirmed_state, 0)

    stack_mask = 0
    red_hz_x10 = 0
    yel_hz_x10 = 0
    if not health_ok:
        stack_mask = FAIL_SAFE_BIT
    elif result.stack_lights:
        st = result.stack_lights[0]
        if st.occluded or "UNKNOWN" in st.summary_label:
            stack_mask = FAIL_SAFE_BIT
        else:
            r_ch = st.channels.get("RED")
            y_ch = st.channels.get("YELLOW")
            g_ch = st.channels.get("GREEN")
            if r_ch:
                stack_mask |= _encode_channel_bits(r_ch.state)
                red_hz_x10 = int(round(r_ch.blink_hz * 10))
            if y_ch:
                stack_mask |= _encode_channel_bits(y_ch.state) << 3
                yel_hz_x10 = int(round(y_ch.blink_hz * 10))
            if g_ch:
                stack_mask |= _encode_channel_bits(g_ch.state) << 6

    return IndustrialRegisterFrame(
        reg_40001_health=health_ok,
        reg_40002_face_status=face_code,
        reg_40003_face_count=len(result.faces),
        reg_40004_traffic_state=tl_code,
        reg_40005_stack_bitmask=stack_mask,
        reg_40006_red_hz_x10=red_hz_x10,
        reg_40007_yellow_hz_x10=yel_hz_x10,
        reg_40008_latency_ms=int(round(result.telemetry.total_ms)),
    )


class JSONLEventSink:
    """Optional append-only JSON-Lines sink for MES / SCADA offline replay."""

    def __init__(self, out_path: Path, enabled: bool = False):
        self.out_path = out_path
        self.enabled = enabled
        if self.enabled:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, result: PipelineResult) -> Dict[str, Any]:
        regs = encode_industrial_registers(result)
        payload = {
            "ts": round(result.telemetry.timestamp, 3),
            "frame": result.telemetry.frame_index,
            "registers": regs.to_register_list(),
            "alerts": list(result.alerts),
        }
        if self.enabled:
            with self.out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return payload
