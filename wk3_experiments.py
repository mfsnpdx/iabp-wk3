"""Experimental pressure-only WK3 variants. No production defaults are changed."""
from wave_dn import Config, Event
from wk_research import ResearchDetector


class CandidateWK3(ResearchDetector):
    """Two separable causal experiments, for ablation in offline replays only."""

    def __init__(self, fs, *, elevated_foot=False, allow_positive=False):
        self.elevated_foot = elevated_foot
        self.allow_positive = allow_positive
        super().__init__(Config(fs), resistance="fixed", min_cycle_s=1/3)

    def _accept_rise(self, i, events):
        if not super()._accept_rise(i, events):
            return False
        # A second rise while pressure is still high may belong to the same pulse.
        # Limit memory to 650 ms so that pressure drift cannot latch the gate.
        if (self.elevated_foot and self.accepted_foot is not None
                and self.foot_index-self.accepted_foot < .65*self.config.fs
                and self.foot_pressure > self.previous_foot_pressure + .45*self.last_excursion):
            events.append(Event("suppressed_upstroke", self.beat, self.foot_index,
                                i, "elevated_foot"))
            return False
        self.previous_foot_pressure = self.foot_pressure
        return True

    def _pressure_step(self, i, p, cycle, events):
        old_q = self.flow
        q, rp = super()._pressure_step(i, p, cycle, events)
        # Same downcrossing level as the WK hint. Continue to wait for a
        # confirmed trough. The original negative minimum remains eligible.
        if (self.allow_positive and self.active and self.predicted and q < old_q
                and 0 <= q < self.config.fraction*self.peak_flow):
            self.negative_min = i
        return q, rp


class ReboundWK3(ResearchDetector):
    """Keep the first negative flow minimum. Allow an earlier positive minimum
    only with a pressure rebound. Optional fast-rise rescue is independent.
    All decisions are made on the current or earlier samples.
    """

    def __init__(self, fs, *, fast=False):
        self.fast = fast
        super().__init__(Config(fs), resistance="fixed", min_cycle_s=1/3)

    def _accept_rise(self, i, events):
        if self.fast and self.accepted_foot is not None:
            gap = self.foot_index - self.accepted_foot
            if (.25*self.config.fs <= gap < self.min_cycle_samples
                    and self.foot_pressure <= self.last_base + .15*self.last_excursion
                    and self.pressure - self.foot_pressure >= .75*self.last_excursion):
                self.last_base = self.foot_pressure
                return True
        if super()._accept_rise(i, events):
            self.last_base = self.foot_pressure
            return True
        return False

    def _pressure_step(self, i, p, cycle, events):
        old_q, old_p, beat = self.flow, self.pressure, self.beat
        q, rp = super()._pressure_step(i, p, cycle, events)
        if self.beat != beat:
            self.systolic = old_p
            self.systolic_i = i-1
            self.pending = None
            self.falling = False
        if self.active:
            if q < old_q:
                self.falling = True
                self.pending = None
            elif q > old_q and self.falling:
                self.falling = False
                if (0 <= old_q <= .30*self.peak_flow
                        and i-1-self.systolic_i >= .03*self.config.fs
                        and self.systolic-old_p >= .25*self.last_excursion):
                    self.pending = i-1
                    self.low = old_p
            if self.pending is not None:
                self.low = min(self.low,p)
            if (self.pending is not None and i-self.pending <= .04*self.config.fs
                    and p-self.low >= max(1.5,.03*self.last_excursion)):
                events.append(Event("dn",self.beat,self.pending,i,"rebound"))
                self.active = False
        return q,rp
