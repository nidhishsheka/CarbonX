# Accounting audit (Phase 12, checkpoint 1)

Question from an external review of Phase 10: do the legacy accounting pipeline and the digital-twin pipeline share one data model?
**No.** Verified in the code, not assumed.

## The two pipelines

| | Legacy (compliance) | Twin (operations) |
|---|---|---|
| Input table | `Activity_Data(est_id, source_id, quantity, period)` | `Ops_Period` (monthly production, kWh, GJ fuel, renewable share, ...) + `Plant_Profile` |
| Factors | `Emission_Factor` rows (one active per source), units per source (kg, litre, kWh, m3) | constants in `app/twin/specs.py` (IPCC-style kg CO2e per GJ, a grid factor on the plant profile) |
| Calculation | DB trigger `auto_emission_record`: `quantity x factor` into `Emission_Record(activity_id, emission_kg)` | `twin/accounting.emissions()`: pure function, computed on read, **never stored** |
| Scopes | none | scope 1, 2, 3; `regulated = 1 + 2` |
| Feeds credits? | **Yes**: trigger `update_carbon_credit` -> `Carbon_Credit.credit` -> wallet (`sync_wallet_from_credit`; **retired in checkpoint 5**: the wallet now mirrors serial holdings) | **No**: nothing writes the regulated total to `Carbon_Credit` |

## Defects found
1. **Disjoint data.** The same plant can have an `Ops_Period` history and an `Activity_Data` history with no link between them. The twin can say a plant emitted X while the compliance report (and so the wallet) says Y.
2. **No lineage on the legacy record.** `Emission_Record` stores only kilograms. It does not reference the factor row used, so a factor change silently makes stored records inconsistent with the active factor, and nothing says which factor produced a number. `Emission_Factor` carries no source, citation, version, geography or unit-of-record beyond `effective_year`.
3. **No lineage on the twin result.** Results are recomputed from constants, so there is no record of which constants or methodology version produced a reported figure.
4. **Credit = allowance surplus.** `Carbon_Report_View.carbon_credit = (baseline x (1 - policy%) - actual) / 1000` is a regulatory surplus. It is not a verified offset (no additionality, verification or issuance). This phase relabels it "allowance surplus" in the UI; the column name `carbon_credit` is kept in the database for compatibility.
5. **Simulated balances bypass accounting.** `market/populate.py` writes opening credit balances directly (demo data only; documented).
6. The two pipelines use different units and factor values for the same fuel (legacy natural gas 2.03 kg/m3 versus the twin's 56.1 kg/GJ), so they cannot be reconciled by inspection.

## Plan (next checkpoints)
* One canonical `Emission_Calc` record per activity with factor id/version, methodology version, scope, provenance and verification status; both pipelines write to it.
* A credit lifecycle (issuance with approval, vintages, serial ranges, transfer, retirement) enforced by database triggers; the allowance surplus no longer mints tradable units by itself.
* Extend ledger anchoring to issuance and retirement events.
* An MRV-lite verification workflow.

## Status after checkpoint 2
* `Emission_Calc` now holds one lineage record per figure from both pipelines (factor value and where it lives, methodology version,
  scope, provenance, verification status, hash of the inputs). It is derived data: the trigger and `twin/accounting.py` still own the
  arithmetic, and `emission_calc.verify()` re-derives every record to find missing, stale, orphaned and unidentified-factor rows.
* A figure that is recalculated to a different value loses its approval; provenance is declared per establishment (`Est_Provenance`), never guessed.
* `emission_calc.reconcile()` and `/accounting` put the two pipelines side by side. **This does not make them agree**: they still use different factors
  and units (defect 6). It makes the disagreement visible and attributable. Choosing one factor set per fuel is a decision for a person with the methodology.
* Legacy factors are labelled "illustrative default": no official source is claimed for them.
