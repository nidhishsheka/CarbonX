"""Physical constants and sector specifications for the carbon accounting / digital-twin engine.

EVERY NUMBER HERE IS AN ILLUSTRATIVE, ORDER-OF-MAGNITUDE DEFAULT, not an official inventory value. Fuel factors
are rounded IPCC 2006 default CO2 factors; sector intensities are round numbers chosen to land in the right
ballpark. Replace them with audited factors before using results for anything regulatory. They are data on
purpose: nothing else in the engine hard-codes a sector.

Units: production in tonnes of product / month, electricity in kWh, fuel in GJ (thermal), emissions in kg CO2e.
"""
from dataclasses import dataclass

METHODOLOGY_VERSION = "twin-accounting-1"   # bump when any factor or formula in this engine changes
HOURS_MAX = 744.0                 # 31 days x 24 h: the most operating hours a month can have

# kg CO2e per GJ of fuel burned (rounded IPCC 2006 defaults). Biomass: only the non-biogenic CH4/N2O share;
# its biogenic CO2 is reported as 0 in inventories.
FUEL_FACTORS = {"natural_gas": 56.1, "diesel": 74.1, "coal": 94.6, "biomass": 2.0}
WASTE_KG_PER_T = 450.0            # mixed-waste disposal (illustrative)
DEFAULT_GRID_KG_PER_KWH = 0.82    # same default as the Emission_Factor table

# ---- physics of the forward model (the "twin")
AGE_INTENSITY_PER_YEAR = 0.012    # equipment loses ~1.2% efficiency per year of age
PARTIAL_LOAD_ELEC = 0.35          # extra specific electricity when running below capacity: x(1 + k(1-u)^2)
PARTIAL_LOAD_FUEL = 0.20
BASE_LOAD_SHARE = 0.025           # idle/auxiliary load as a share of full-capacity average power
AUTOMATION_BASE_SAVING = 0.30     # a fully automated plant has 30% less base load
COOLING_COEFF = 0.006             # extra electricity per degree above the threshold, as a share of full-capacity use
COOLING_THRESHOLD_C = 26.0
WASTE_AGE_PER_YEAR = 0.008
MGMT_FACTOR_BEST, MGMT_FACTOR_WORST = 0.88, 1.12      # intensity multiplier for management score 1.0 / 0.0


@dataclass(frozen=True)
class SectorSpec:
    key: str
    label: str
    elec_kwh_per_t: float          # specific electricity at full load
    fuel_gj_per_t: float           # specific fuel at full load
    process_kg_per_t: float        # non-energy process emissions (e.g. calcination)
    material_t_per_t: float        # raw material consumed per tonne of product
    material_kg_per_t: float       # upstream (scope 3) emissions per tonne of raw material
    waste_t_per_t: float
    capacity_t_range: tuple        # monthly nameplate capacity range, used by the simulator
    intensity_band: tuple          # sanity band for scope 1+2 t CO2e per t of product at normal operation


SECTORS = {s.key: s for s in [
    SectorSpec("steel", "Steel", 450, 16.0, 300, 1.6, 120, 0.05, (500, 3500), (1.5, 3.0)),
    SectorSpec("cement", "Cement", 105, 3.2, 520, 1.5, 15, 0.01, (3000, 25000), (0.55, 1.1)),
    SectorSpec("paper", "Paper", 900, 11.0, 0, 1.1, 200, 0.10, (800, 6000), (0.8, 2.2)),
    SectorSpec("chemical", "Chemical", 250, 28.0, 900, 1.0, 300, 0.04, (600, 5000), (1.5, 3.4)),
    SectorSpec("textile", "Textile", 1800, 14.0, 0, 1.05, 2500, 0.12, (150, 1500), (1.4, 4.0)),
    SectorSpec("automobile", "Automobile", 700, 6.0, 20, 1.2, 2000, 0.06, (400, 4000), (0.5, 1.6)),
    SectorSpec("generic", "Generic manufacturing", 500, 8.0, 100, 1.1, 500, 0.06, (300, 4000), (0.6, 2.5)),
]}
SIM_SECTORS = ["steel", "cement", "paper", "chemical", "textile", "automobile"]


def sector_spec(name):
    """Establishment.est_type ('Steel', 'steel ', ...) -> a spec; anything unknown is 'generic'."""
    return SECTORS.get(str(name or "").strip().lower(), SECTORS["generic"])
