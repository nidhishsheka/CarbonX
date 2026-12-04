# Emissions, allowed limits and carbon credits

## How an establishment's emissions and allowed limit work
Each establishment records activities (fuel, electricity and so on). An emission factor turns each quantity into kilograms of CO2. The sum is the
actual emission. The allowed limit comes from a baseline emission and a required reduction percentage. Credits are earned when actual emissions are below
the allowed limit; the shortfall when emissions are above the limit has to be covered by buying credits.

## How the risk score works
The carbon risk score is a transparent rule-based number from 0 to 100, not a fitted model, because there is no labelled history of bad outcomes to train on.
It adds five capped components: position (how much of the allowed limit is used, up to 35), trajectory (whether the emission forecast crosses the limit soon, up to 25),
volatility (how erratic emissions are, up to 10), coverage (how much of a deficit is not covered by credits held, up to 10) and behaviour (anomaly alerts involving the
establishment, up to 20). Bands are Low 0 to 30, Medium 31 to 60, High 61 to 80 and Critical 81 to 100. The weights are judgement calls, so the breakdown is always shown.

## Emission forecasts
The emission forecast is a linear trend with an 80 percent prediction interval and needs at least three periods of data. It also estimates when an establishment will cross its limit.
