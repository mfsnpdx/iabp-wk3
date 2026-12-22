"""Causal research implementation of the Hoeksel/Donelli pressure-to-flow method."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


@dataclass(frozen=True)
class Config:
    fs: float
    z0: float = 0.061          # mmHg s/mL
    compliance: float = 1.99   # mL/mmHg
    initial_rp: float = 1.0    # mmHg s/mL, engineering initial condition
    gain: float = 0.04         # mmHg s²/mL²
    fraction: float = 0.20
    gate: str = "absolute"     # 15 mmHg or 15% of last accepted pulse excursion
    external_cycles: bool = False

    def __post_init__(self):
        for name in ("fs", "z0", "compliance", "initial_rp"):
            x = getattr(self, name)
            if not math.isfinite(x) or x <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.fs <= 30:
            raise ValueError("sample rate must exceed 30 Hz for the 15 Hz low-pass")
        if not math.isfinite(self.gain) or self.gain < 0:
            raise ValueError("gain must be finite and nonnegative")
        if not 0 <= self.fraction < 1:
            raise ValueError("fraction must be in [0, 1)")
        if self.gate not in ("absolute", "relative"):
            raise ValueError("gate must be absolute or relative")


@dataclass(frozen=True)
class Event:
    kind: str
    beat: int
    sample: int            # time assigned to the feature, in the input timebase
    emitted_sample: int    # newest input sample needed to make the decision
    reason: str = ""


@dataclass
class Trace:
    filtered_pressure: np.ndarray
    flow: np.ndarray
    resistance: np.ndarray
    events: list[Event]


class Detector:
    """Feed uniformly sampled mmHg. One instance per continuous recording."""

    def __init__(self, config: Config):
        self.config = config
        self.sos = butter(3, 15, fs=config.fs, btype="lowpass", output="sos")
        self.zi_unit = sosfilt_zi(self.sos)
        self.sample_count = 0
        self.beat = 0
        self.finished = False
        self._reset_segment()

    def _reset_segment(self):
        self.zi = None
        self.pressure = None
        self.flow = 0.0
        self.rp = self.config.initial_rp
        self.previous_rp = self.rp
        self.rising = False
        self.active = False
        self.may_start = not self.config.external_cycles
        self.last_excursion = None
        self.negative_min = None

    def _close(self, i, reason, events):
        if self.active:
            events.append(Event("no_dn", self.beat, i, i, reason))
            self.active = False

    def _update_resistance(self, i, events):
        updated = self.rp + self.config.gain * self.foot_flow
        if math.isfinite(updated) and updated > 0:
            self.rp = updated
        else:
            events.append(Event("rp_update_skipped", self.beat, i, i,
                                "nonpositive_or_nonfinite"))

    def _accept_rise(self, i, events):
        return True

    def _inverse_flow(self, p):
        cfg = self.config
        # Trapezoidal integration of C*dPw/dt=q-Pw/Rp, Pw=P-Z0*q.
        g = 2 * cfg.compliance * cfg.fs
        old_g = 1 / self.previous_rp
        new_g = 1 / self.rp
        return (g * (p - self.pressure) + new_g * p + old_g * self.pressure
                + (cfg.z0 * (g - old_g) - 1) * self.flow) / (1 + cfg.z0 * (g + new_g))

    def _pressure_step(self, i, p, cycle, events):
        cfg = self.config
        if cycle:
            self._close(i, "next_cycle", events)
            self.may_start = True
            self.rising = False
        old_p = self.pressure
        old_q = self.flow
        used_rp = self.rp
        if old_p is None:
            self.pressure = p
            return 0.0, used_rp

        q = self._inverse_flow(p)

        if p > old_p:
            if not self.rising:
                self.foot_pressure = old_p
                self.foot_flow = old_q
                self.foot_index = i - 1
                self.rise_peak_flow = old_q
            self.rising = True
            self.rise_peak_flow = max(self.rise_peak_flow, q)
        elif p < old_p and self.rising:
            self.rising = False
            excursion = old_p - self.foot_pressure
            gate = 15.0
            if cfg.gate == "relative" and self.last_excursion is not None:
                gate = 0.15 * self.last_excursion
            if self.may_start and excursion > gate and self._accept_rise(i, events):
                self._close(i, "next_upstroke", events)
                self.beat += 1
                self.active = True
                self.may_start = not cfg.external_cycles
                self.predicted = False
                self.negative_min = None
                self.peak_flow = self.rise_peak_flow
                self.last_excursion = excursion
                events.append(Event("upstroke", self.beat, self.foot_index, i))
                self._update_resistance(i, events)
        elif self.rising:  # pressure plateau during a rising limb
            self.rise_peak_flow = max(self.rise_peak_flow, q)

        if self.active:
            self.peak_flow = max(self.peak_flow, q)
            threshold = cfg.fraction * self.peak_flow
            if not self.predicted and self.peak_flow > 0 and old_q > threshold >= q:
                events.append(Event("prediction", self.beat, i, i))
                self.predicted = True
            if q < old_q:
                self.negative_min = i if q < 0 else None
            elif q > old_q and self.negative_min is not None:
                # A plateau is assigned to its first minimum; only a rise confirms it.
                events.append(Event("dn", self.beat, self.negative_min, i))
                self.active = False
        self.pressure, self.flow, self.previous_rp = p, q, used_rp
        return q, used_rp

    def process(self, pressure, cycle_starts=None) -> Trace:
        """Process an arbitrary block. NaN/Inf starts a new independent segment.

        With external_cycles=True, a 1 marks a native cycle opening known at
        that sample (e.g. a causal ECG trigger). Accept at most one upstroke
        per opening. An absent mask means no new cycle openings in this block.
        """
        if self.finished:
            raise ValueError("stream has already finished")
        x = np.asarray(pressure, dtype=float)
        if x.ndim != 1:
            raise ValueError("pressure must be one-dimensional")
        cycles = None
        if cycle_starts is not None:
            cycles = np.asarray(cycle_starts)
            if not self.config.external_cycles or cycles.shape != x.shape:
                raise ValueError("cycle mask requires external_cycles=True and matching shape")
            if not np.isin(cycles, [0, 1]).all():
                raise ValueError("cycle mask must contain only 0 and 1")
        filtered = np.full(len(x), np.nan)
        flow = np.full(len(x), np.nan)
        resistance = np.full(len(x), np.nan)
        events = []
        valid = np.isfinite(x)
        boundaries = np.flatnonzero(valid[1:] != valid[:-1]) + 1
        start = 0
        for stop in (*boundaries, len(x)):
            if start == stop:
                break
            if valid[start]:
                if self.zi is None:
                    self.zi = self.zi_unit * x[start]
                filtered[start:stop], self.zi = sosfilt(self.sos, x[start:stop], zi=self.zi)
                for j in range(start, stop):
                    cycle = cycles is not None and bool(cycles[j])
                    flow[j], resistance[j] = self._pressure_step(
                        self.sample_count + j, float(filtered[j]), cycle, events)
            else:
                self._close(self.sample_count + start, "signal_gap", events)
                self._reset_segment()
            start = stop
        self.sample_count += len(x)
        return Trace(filtered, flow, resistance, events)

    def finish(self) -> list[Event]:
        """Report a last incomplete detection without inventing a final valley."""
        events = []
        self._close(self.sample_count - 1, "end_of_record", events)
        self.finished = True
        return events

    def step(self, pressure: float, *, cycle_start: bool = False) -> list[Event]:
        """Return events immediately on arrival of one sample, on the same clock as process()."""
        if cycle_start and not self.config.external_cycles:
            raise ValueError("cycle_start requires external_cycles=True")
        starts = [cycle_start] if self.config.external_cycles else None
        return self.process([pressure], starts).events
