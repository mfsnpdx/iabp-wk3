"""Opt-in causal DN experiments. Pressure is in mmHg; time is on the input clock."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq
from scipy.signal import lfilter

from wave_dn import Config, Detector, Event


@dataclass(frozen=True)
class Aorta:
    """Pressure-area example in US5400793A, column 7. Area in cm²."""

    age: float
    sex: str

    def __post_init__(self):
        if self.sex not in ("M", "F") or not 18 <= self.age <= 100:
            raise ValueError("an adult age and documented M/F coefficient group are required")

    @property
    def parameters(self):
        male = self.sex == "M"
        return (5.62 if male else 4.12, (76 if male else 72)-0.89*self.age,
                57-0.44*self.age)

    def volume(self, pressure):
        area_max, center, width = self.parameters
        return 60 * area_max * (0.5 + math.atan((pressure-center)/width)/math.pi)

    def impedance(self, pressure):
        area_max, center, width = self.parameters
        u = (pressure-center)/width
        area = area_max * (0.5 + math.atan(u)/math.pi)
        slope = area_max / (math.pi*width*(1+u*u))
        # Density 1.06 g/cm³; 1 mmHg = 1333.22 dyn/cm².
        return math.sqrt(1.06/(1333.22 * area * slope))


def endpoint_pressure(rp, compliance, fs, initial_reservoir, systolic_flow, diastolic_steps):
    """Forward constant-C reservoir; inlet flow is zero AFTER the identified DN."""
    gain = 1 / (2*fs*compliance + 1/rp)
    pole = (2*fs*compliance - 1/rp)*gain
    forcing = gain*(systolic_flow[1:] + systolic_flow[:-1])
    reservoir = initial_reservoir
    if len(forcing):
        values, _ = lfilter([1.0], [1.0, -pole], forcing, zi=[pole*reservoir])
        reservoir = values[-1]
    # First diastolic step still uses the previous endpoint's flow in Tustin.
    return (pole*reservoir + gain*systolic_flow[-1])*pole**(diastolic_steps-1)


class ResearchDetector(Detector):
    def __init__(self, config: Config, *, resistance="feedback",
                 aorta=None, pressure_impedance=False, min_cycle_s=0.0):
        if resistance not in ("feedback", "fixed", "end_match"):
            raise ValueError("unknown resistance method")
        if pressure_impedance and aorta is None:
            raise ValueError("pressure-dependent impedance requires a pressure-area model")
        if aorta is not None and resistance == "end_match":
            raise ValueError("this endpoint solver uses constant compliance")
        self.resistance_method = resistance
        self.aorta = aorta
        self.pressure_impedance = pressure_impedance
        if not math.isfinite(min_cycle_s) or min_cycle_s < 0:
            raise ValueError("minimum pressure-foot separation must be finite and nonnegative")
        self.min_cycle_samples = min_cycle_s * config.fs
        super().__init__(config)

    def _reset_segment(self):
        super()._reset_segment()
        self.accepted_foot = None
        self.confirmed_valley = None
        self.cycles_since_foot = 0
        if self.resistance_method == "end_match":
            self.samples = deque(maxlen=math.ceil(8*self.config.fs)+2)

    def _inverse_flow(self, pressure):
        if self.aorta is None:
            return super()._inverse_flow(pressure)
        # Impedance acts at the inlet; storage is evaluated at reservoir pressure.
        z = self.aorta.impedance(pressure) if self.pressure_impedance else self.config.z0
        previous_z = self.aorta.impedance(self.pressure) if self.pressure_impedance else self.config.z0
        old_w = self.pressure - previous_z*self.flow
        old_net = self.flow - old_w/self.previous_rp
        slope = 1/z + 1/self.rp
        target = (old_net + pressure/z)/slope
        old_v = self.aorta.volume(old_w)

        def balance(w):
            return 2*self.config.fs*(self.aorta.volume(w)-old_v) + slope*(w-target)

        w = old_w if target == old_w else brentq(balance, min(old_w,target), max(old_w,target))
        return (pressure-w)/z

    def _accept_rise(self, i, events):
        if self.accepted_foot is not None and self.foot_index-self.accepted_foot < self.min_cycle_samples:
            events.append(Event("suppressed_upstroke",self.beat,self.foot_index,i,"minimum_foot_separation"))
            return False
        return True

    def _update_resistance(self, i, events):
        if self.resistance_method == "feedback":
            super()._update_resistance(i, events)
        elif self.resistance_method == "end_match":
            reason = self._match_previous_beat()
            kind = "rp_update_skipped" if reason else "rp_updated"
            events.append(Event(kind, self.beat, i, i, reason or "previous_beat_endpoint"))
            self.confirmed_valley = None
        self.accepted_foot = self.foot_index
        self.cycles_since_foot = 0

    def _match_previous_beat(self):
        start, valley, end = self.accepted_foot, self.confirmed_valley, self.foot_index
        if start is None or valley is None or not start < valley < end:
            return "no_complete_systole_diastole"
        first = self.samples[0][0]
        if start < first:
            return "beat_exceeds_history"
        data = list(self.samples)
        _, p0, q0 = data[start-first]
        flow = np.array([row[2] for row in data[start-first:valley-first+1]])
        cfg = self.config
        def error(rp):
            return endpoint_pressure(rp, cfg.compliance, cfg.fs, p0-cfg.z0*q0, flow,
                                     end-valley) - self.foot_pressure
        lower, upper = 0.05, 10.0  # Engineering search bracket in mmHg s/mL.
        if error(lower)*error(upper) > 0:
            return "endpoint_outside_bracket"
        self.rp = brentq(error, lower, upper)
        return ""

    def _pressure_step(self, i, p, cycle, events):
        if self.resistance_method == "end_match" and cycle:
            self.cycles_since_foot += 1
            if self.cycles_since_foot > 1:
                self.accepted_foot = self.confirmed_valley = None
        before = len(events)
        q, rp = super()._pressure_step(i, p, cycle, events)
        if self.resistance_method == "end_match":
            self.samples.append((i,p,q))
            for e in events[before:]:
                if e.kind == "dn":
                    self.confirmed_valley = e.sample
        return q, rp


class TwoElementControl(ResearchDetector):
    """Two-element pressure-to-flow control with fixed Rp and causal volume difference."""
    def __init__(self, config, wall=None, *, min_cycle_s=0.):
        self.wall_parameters = wall
        super().__init__(config, resistance="fixed", min_cycle_s=min_cycle_s)

    def _inverse_flow(self, pressure):
        if self.wall_parameters is None:
            dv = self.config.compliance*(pressure-self.pressure)
        else:
            area,center,width,length = self.wall_parameters
            dv = length*area/math.pi*(math.atan((pressure-center)/width)-
                                      math.atan((self.pressure-center)/width))
        return self.config.fs*dv+pressure/self.rp

