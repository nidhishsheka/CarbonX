"""The menu of interventions a plant could buy, with ILLUSTRATIVE costs, and the decision problem built from it.

Honesty first: the PHYSICS of what each intervention does comes from the calibrated digital twin; the COSTS below are
assumptions I wrote down so the optimisers have something to trade against. They are not market data, they are scaled
from the plant's own size, and every one can be overridden per request (`cost_multipliers`). Change them and the optimum
changes; that is the point of showing them.

An option belongs to a GROUP (renewable supply, electricity efficiency, ...). A plan picks at most one level per group
(level 0 = do nothing), so a plan is a short vector of small integers. That makes the space small enough to enumerate
exactly, which is what lets the MILP, genetic algorithm and particle swarm be graded against the true optimum.
"""
from dataclasses import dataclass, field
from functools import lru_cache

from ..twin import scenario as SC
from ..twin import specs as S

# ---- illustrative unit costs (INR). The structure matters more than the numbers.
RENEWABLE_PREMIUM_INR_PER_KWH = 0.6        # net annual premium of renewable supply over grid power
ELEC_EFF_CAPEX_PER_KWH_SAVED = 12.0        # capex per kWh/yr saved (drives, compressors, heat recovery)
FUEL_EFF_CAPEX_PER_GJ_SAVED = 350.0
FUEL_SWITCH_CAPEX_PER_GJ = 120.0           # burner / boiler conversion per GJ/yr of fuel use
AUTOMATION_CAPEX_PER_CAP_T = 40_000.0      # per tonne/month of nameplate capacity per 1.0 of automation level
MGMT_OPEX_PER_CAP_T = 20_000.0             # energy-management programme, per tonne/month of capacity per 1.0 of score, per year
PROCESS_OPT_CAPEX_PER_T_CO2 = 2_500.0      # per tonne CO2/yr of process emissions abated
FUEL_PRICE_INR_PER_GJ = {"coal": 450.0, "diesel": 2600.0, "natural_gas": 1500.0, "biomass": 700.0}
ELEC_PRICE_INR_PER_KWH = 8.0
LIFETIME_YEARS = {"renewable": 1, "elec_eff": 10, "fuel_eff": 12, "fuel_switch": 15, "automation": 10, "mgmt": 1, "process": 10}

GROUP_LABELS = {"renewable": "Renewable electricity supply", "elec_eff": "Electricity efficiency retrofit", "fuel_eff": "Fuel efficiency upgrade",
                "fuel_switch": "Fuel switch", "automation": "Automation", "mgmt": "Energy-management programme", "process": "Process optimisation"}


@dataclass(frozen=True)
class Option:
    group: str
    level: int                  # 1..n within its group
    label: str
    fields: dict                # Scenario fields this option sets
    capex_inr: float            # one-off, in the year installed
    opex_inr: float             # every year it is in service
    life_years: int
    bill_savings_inr: float = 0.0          # energy-bill savings per year, reported separately and NEVER netted from the budgeted cost:
                                           # a budget limits what you spend, so every option's cost is >= 0 (the empty plan costs 0)

    @property
    def annualised_inr(self):
        return self.capex_inr / self.life_years + self.opex_inr


@dataclass(frozen=True)
class Scale:
    """How big the plant is, measured from its calibrated twin's baseline year."""
    electricity_kwh: float
    fuel_gj: float
    process_kg: float
    capacity_t: float
    fuel_type: str
    renewable_share: float
    automation: float
    mgmt_score: float


def scale_from(months, k):
    t = SC.run(months, k)["totals"]
    last = months[-1].plant
    return Scale(t["electricity_kwh"], t["fuel_gj"], t["process_kg"], last.capacity_t, last.fuel_type,
                 sum(m.renewable_share for m in months) / len(months), last.automation, last.mgmt_score)


def build_options(sc, multipliers=None):
    """group -> [Option]. Options that cannot help this plant (already 100% renewable, no process emissions, ...) are omitted."""
    mult = {g: 1.0 for g in GROUP_LABELS}
    mult.update(multipliers or {})
    out = {}

    def add(group, level, label, fields, capex=0.0, opex=0.0, savings=0.0):
        m = mult[group]
        out.setdefault(group, []).append(Option(group, level, label, fields, capex * m, opex * m, LIFETIME_YEARS[group], savings))

    headroom = 1.0 - sc.renewable_share
    for lvl, step in enumerate((0.10, 0.25, 0.50), 1):
        d = min(step, headroom)
        if d >= 0.02 and (lvl == 1 or d > out["renewable"][-1].fields["renewable_share_add"] + 1e-9):
            add("renewable", len(out.get("renewable", [])) + 1, f"+{d * 100:.0f} pp renewable electricity", {"renewable_share_add": d}, opex=RENEWABLE_PREMIUM_INR_PER_KWH * sc.electricity_kwh * d)
    for lvl, e in enumerate((0.05, 0.10, 0.15), 1):
        saved = sc.electricity_kwh * e
        add("elec_eff", lvl, f"{e * 100:.0f}% electricity efficiency", {"eff_elec": e}, capex=ELEC_EFF_CAPEX_PER_KWH_SAVED * saved, savings=ELEC_PRICE_INR_PER_KWH * saved)
    if sc.fuel_gj > 0:
        for lvl, e in enumerate((0.05, 0.10), 1):
            saved = sc.fuel_gj * e
            add("fuel_eff", lvl, f"{e * 100:.0f}% fuel efficiency", {"eff_fuel": e}, capex=FUEL_EFF_CAPEX_PER_GJ_SAVED * saved, savings=FUEL_PRICE_INR_PER_GJ[sc.fuel_type] * saved)
        cleaner = sorted((f for f in S.FUEL_FACTORS if S.FUEL_FACTORS[f] < S.FUEL_FACTORS[sc.fuel_type]), key=lambda f: -S.FUEL_FACTORS[f])
        for lvl, f in enumerate(cleaner, 1):
            diff = (FUEL_PRICE_INR_PER_GJ[f] - FUEL_PRICE_INR_PER_GJ[sc.fuel_type]) * sc.fuel_gj          # + dearer fuel, - cheaper fuel
            add("fuel_switch", lvl, f"switch {sc.fuel_type.replace('_', ' ')} to {f.replace('_', ' ')}", {"fuel_type": f},
                capex=FUEL_SWITCH_CAPEX_PER_GJ * sc.fuel_gj, opex=max(diff, 0.0), savings=max(-diff, 0.0))
    for lvl, a in enumerate((0.2, 0.4), 1):
        d = min(a, 1.0 - sc.automation)
        if d >= 0.05 and (lvl == 1 or d > out["automation"][-1].fields["automation_add"] + 1e-9):
            add("automation", len(out.get("automation", [])) + 1, f"+{d:.2f} automation", {"automation_add": d}, capex=AUTOMATION_CAPEX_PER_CAP_T * sc.capacity_t * d)
    for lvl, a in enumerate((0.1, 0.2), 1):
        d = min(a, 1.0 - sc.mgmt_score)
        if d >= 0.05 and (lvl == 1 or d > out["mgmt"][-1].fields["mgmt_add"] + 1e-9):
            add("mgmt", len(out.get("mgmt", [])) + 1, f"+{d:.2f} management score", {"mgmt_add": d}, opex=MGMT_OPEX_PER_CAP_T * sc.capacity_t * d)
    if sc.process_kg > 0:
        for lvl, p in enumerate((0.03, 0.06), 1):
            add("process", lvl, f"{p * 100:.0f}% process-emission reduction", {"process_opt": p}, capex=PROCESS_OPT_CAPEX_PER_T_CO2 * sc.process_kg / 1000.0 * p)
    return out


def merge(options):
    """One Scenario from a set of options (at most one per group, so their fields never collide)."""
    fields = {}
    for o in options:
        fields.update(o.fields)
    return SC.Scenario(label="plan", **fields)


class Problem:
    """A decision problem over the catalogue for one calibrated plant. `levels` is a tuple, one int per group (0 = none)."""

    def __init__(self, months, k, multipliers=None, only=None):
        self.months, self.k = months, k
        self.scale = scale_from(months, k)
        self.catalogue = build_options(self.scale, multipliers)
        if only is not None:                                              # restrict to some groups (tests, what-if on a subset)
            self.catalogue = {g: o for g, o in self.catalogue.items() if g in only}
        self.groups = list(self.catalogue)
        self.n_levels = [len(self.catalogue[g]) for g in self.groups]          # choices per group are 0..n
        self.baseline = SC.regulated_total(months, k)
        self._memo = {}

    @property
    def space_size(self):
        size = 1
        for n in self.n_levels:
            size *= n + 1
        return size

    def options_of(self, levels):
        return [self.catalogue[g][l - 1] for g, l in zip(self.groups, levels) if l > 0]

    def cost(self, levels):
        return sum(o.annualised_inr for o in self.options_of(levels))

    def emissions(self, levels):
        levels = tuple(int(x) for x in levels)
        if levels not in self._memo:
            self._memo[levels] = SC.regulated_total(self.months, self.k, merge(self.options_of(levels)))
        return self._memo[levels]

    def evaluate(self, levels):
        return self.emissions(levels), self.cost(levels)

    def describe(self, levels):
        opts = self.options_of(levels)
        return {"levels": list(levels), "options": [{"group": o.group, "group_label": GROUP_LABELS[o.group], "label": o.label,
                                                     "capex_inr": o.capex_inr, "opex_inr": o.opex_inr, "annualised_inr": o.annualised_inr,
                                                     "bill_savings_inr": o.bill_savings_inr} for o in opts]}
