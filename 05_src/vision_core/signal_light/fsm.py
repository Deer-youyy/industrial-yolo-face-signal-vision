"""
Industrial Timestamp-Driven State Machines (FSM) for Signal Lights:
  1. StackLightChannelFSM: per-color lamp state machine (OFF / STEADY_ON / BLINK_SLOW / BLINK_FAST / UNKNOWN)
     - Uses true monotonic timestamps (completely immune to FPS drops or jitter)
     - Filters transient PWM single-frame false-OFF glitches (< glitch_max_s)
     - Transitions deterministically to Fail-Safe UNKNOWN after occlusion_timeout_s
     - Maintains a scrolling timeline history buffer for Desktop & Web oscilloscope charts
  2. TrafficLightFSM: hysteresis debounce state machine for road/factory traffic lights
     - Prevents transient color-transition blur (Green -> Yellow -> Red) false alarms
     - Fail-Safe UNKNOWN on loss/occlusion
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np


@dataclass
class ChannelFSMState:
    state: str       # OFF | STEADY_ON | BLINK_SLOW | BLINK_FAST | UNKNOWN
    blink_hz: float
    duty_cycle: float


class StackLightChannelFSM:
    """Per-tier industrial stack-light temporal state machine with PWM glitch rejection."""

    def __init__(
        self,
        window_s: float = 2.40,
        debounce_s: float = 0.25,
        glitch_max_s: float = 0.11,
        fast_blink_hz: float = 1.80,
        occlusion_timeout_s: float = 1.00,
        timeline_history_s: float = 15.0,
    ):
        self.window_s = float(window_s)
        self.debounce_s = float(debounce_s)
        self.glitch_max_s = float(glitch_max_s)
        self.fast_blink_hz = float(fast_blink_hz)
        self.occlusion_timeout_s = float(occlusion_timeout_s)
        self.timeline_history_s = float(timeline_history_s)

        self._samples: Deque[Tuple[float, Optional[bool]]] = deque()
        self._timeline: Deque[Tuple[float, Optional[int]]] = deque()
        self._last_valid_ts: Optional[float] = None
        self.current = ChannelFSMState("UNKNOWN", 0.0, 0.0)

    def reset(self) -> None:
        self._samples.clear()
        self._timeline.clear()
        self._last_valid_ts = None
        self.current = ChannelFSMState("UNKNOWN", 0.0, 0.0)

    def get_timeline(self, now_ts: Optional[float] = None) -> List[Tuple[float, Optional[int]]]:
        if not self._timeline:
            return []
        ref = now_ts if now_ts is not None else self._timeline[-1][0]
        return [(round(t - ref, 2), val) for (t, val) in self._timeline if (ref - t) <= self.timeline_history_s]

    def update(self, ts: float, is_on: Optional[bool]) -> ChannelFSMState:
        if is_on is not None:
            self._last_valid_ts = ts
            tl_val: Optional[int] = 1 if is_on else 0
        else:
            tl_val = None

        self._samples.append((ts, is_on))
        self._timeline.append((ts, tl_val))

        while self._samples and (ts - self._samples[0][0]) > self.window_s:
            self._samples.popleft()
        while self._timeline and (ts - self._timeline[0][0]) > self.timeline_history_s:
            self._timeline.popleft()

        # Fail-Safe occlusion / lost-detection timeout
        if self._last_valid_ts is None or (ts - self._last_valid_ts) >= self.occlusion_timeout_s:
            self.current = ChannelFSMState("UNKNOWN", 0.0, 0.0)
            return self.current

        valid = [(t, s) for (t, s) in self._samples if s is not None]
        if len(valid) < 3:
            self.current = ChannelFSMState("UNKNOWN", 0.0, 0.0)
            return self.current

        # Build contiguous runs: [state_bool, t_start, t_end]
        runs: List[List] = []
        for idx, (t, s) in enumerate(valid):
            t_next = valid[idx + 1][0] if idx + 1 < len(valid) else t
            if not runs or runs[-1][0] != s:
                runs.append([s, t, t_next])
            else:
                runs[-1][2] = t_next

        # Absorb transient single-frame PWM glitches (< glitch_max_s) flanked by same state
        cleaned: List[List] = []
        for i, run in enumerate(runs):
            dur = run[2] - run[1]
            if 0 < i < len(runs) - 1 and dur < self.glitch_max_s and runs[i - 1][0] == runs[i + 1][0]:
                cleaned[-1][2] = run[2]
            else:
                if cleaned and cleaned[-1][0] == run[0]:
                    cleaned[-1][2] = run[2]
                else:
                    cleaned.append(list(run))

        total_dur = max(1e-6, cleaned[-1][2] - cleaned[0][1])
        on_dur = sum((r[2] - r[1]) for r in cleaned if r[0] is True)
        duty = on_dur / total_dur

        # Confirmed OFF -> ON rising edges
        rising_times = [
            cleaned[i][1]
            for i in range(1, len(cleaned))
            if cleaned[i][0] is True and cleaned[i - 1][0] is False
        ]
        transitions = len(cleaned) - 1

        if transitions >= 3 and 0.15 <= duty <= 0.85 and len(rising_times) >= 2:
            periods = np.diff(rising_times)
            mean_period = max(1e-6, float(np.mean(periods)))
            freq_hz = float(1.0 / mean_period)
            st = "BLINK_FAST" if freq_hz >= self.fast_blink_hz else "BLINK_SLOW"
            self.current = ChannelFSMState(st, round(freq_hz, 2), round(duty, 2))
            return self.current

        last_state, last_start, last_end = cleaned[-1]
        if (last_end - last_start) >= self.debounce_s:
            self.current = ChannelFSMState("STEADY_ON" if last_state else "OFF", 0.0, round(duty, 2))
            return self.current

        return self.current


class TrafficLightFSM:
    """Hysteresis debounce state machine for road/factory traffic signal lights."""

    def __init__(self, debounce_s: float = 0.30, occlusion_timeout_s: float = 1.20):
        self.debounce_s = float(debounce_s)
        self.occlusion_timeout_s = float(occlusion_timeout_s)
        self.confirmed_state: str = "UNKNOWN"
        self._candidate_state: Optional[str] = None
        self._candidate_since: float = 0.0
        self._last_seen_ts: Optional[float] = None

    def reset(self) -> None:
        self.confirmed_state = "UNKNOWN"
        self._candidate_state = None
        self._candidate_since = 0.0
        self._last_seen_ts = None

    def update(self, ts: float, raw_state: Optional[str]) -> str:
        if raw_state is None or raw_state == "UNKNOWN":
            if self._last_seen_ts is None or (ts - self._last_seen_ts) >= self.occlusion_timeout_s:
                self.confirmed_state = "UNKNOWN"
                self._candidate_state = None
            return self.confirmed_state

        self._last_seen_ts = ts
        if raw_state == self.confirmed_state:
            self._candidate_state = None
            return self.confirmed_state

        if self._candidate_state != raw_state:
            self._candidate_state = raw_state
            self._candidate_since = ts
        elif (ts - self._candidate_since) >= self.debounce_s:
            self.confirmed_state = raw_state
            self._candidate_state = None

        return self.confirmed_state
