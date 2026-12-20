"""Budget controller and drift monitor: how the system adjusts itself mid-run.

BudgetController (after every batch)
  affordable rate  r* = (budget - reserve - spent) / objects_left
  observed rate    r  = recent cost per object (smoothed)
  knob += gain * ln(r* / r)          over pace -> knob down -> accept more locally (cheaper)
                                     under pace -> knob up  -> escalate more (more accurate)
  knob at its floor and still >15% over pace -> stage 4 off (those docs go to human review)
  knob is capped above at the point where the pilot shows accuracy stops improving
  spent reaches budget - reserve             -> LLM stages off (hard stop)
  The critical-type guard is never relaxed.

DriftMonitor (spot checks)
  3% of locally accepted docs are re-checked by the LLM. For each predicted type c we know,
  from the pilot, how often the LLM normally disagrees with an accepted local answer (b_c).
  If the disagreements seen during the run are too many to be chance (binomial tail p < 1%),
  type c is quarantined: its local answers always escalate for the rest of the run.
"""
import math

from scipy.stats import binom


class BudgetController:
    def __init__(self, budget, n_objects, reserve_frac=0.10, gain=0.5, knob=0.0, kmin=-0.4, kmax=1.0, smooth=0.3):
        self.budget, self.n = budget, n_objects
        self.reserve = budget * reserve_frac
        self.gain, self.knob, self.kmin, self.kmax, self.smooth = gain, knob, kmin, kmax, smooth
        self.spent, self.done = 0.0, 0
        self.rate = None
        self.deep_enabled = True
        self.llm_enabled = True

    def affordable_rate(self):
        left = self.n - self.done
        return max(self.budget - self.reserve - self.spent, 0.0) / left if left else 0.0

    def update(self, batch_cost, batch_objects):
        r_star = self.affordable_rate()          # what we could afford for the docs still to come
        self.spent += batch_cost
        self.done += batch_objects
        r = batch_cost / max(batch_objects, 1)
        self.rate = r if self.rate is None else self.smooth * r + (1 - self.smooth) * self.rate
        if self.spent >= self.budget - self.reserve:
            self.llm_enabled = False
            self.deep_enabled = False
            return
        if r_star > 0 and self.rate > 0:
            self.knob = min(max(self.knob + self.gain * math.log(r_star / self.rate), self.kmin), self.kmax)
        # stage 4 off only when the knob is exhausted; back on only with clear room (no flapping)
        if self.knob <= self.kmin + 1e-9 and self.rate > 1.15 * r_star:
            self.deep_enabled = False
        elif not self.deep_enabled and self.rate < 0.75 * r_star:
            self.deep_enabled = True


class DriftMonitor:
    def __init__(self, baseline_disagree, alpha=0.01, min_n=5, floor=0.02):
        self.b = {int(k): max(v, floor) for k, v in baseline_disagree.items()}
        self.floor, self.alpha, self.min_n = floor, alpha, min_n
        self.n, self.d = {}, {}
        self.quarantined = set()
        self.events = []

    def observe(self, pred, llm_label, when):
        c = int(pred)
        self.n[c] = self.n.get(c, 0) + 1
        self.d[c] = self.d.get(c, 0) + int(llm_label != c)
        if c in self.quarantined or self.n[c] < self.min_n:
            return
        b = self.b.get(c, 0.05)
        p = binom.sf(self.d[c] - 1, self.n[c], b)      # P(at least d disagreements | normal rate b)
        if p < self.alpha:
            self.quarantined.add(c)
            self.events.append(dict(when=when, cls=c, audited=self.n[c], disagreed=self.d[c], baseline=b, p_value=float(p)))
