# Market intelligence

## Price forecast
The price forecast is a ridge regression on past returns, and it is only used if it beats a random walk out of sample. If it does not, the page claims no drift and shows only a volatility-scaled range.
A forecast is a statement about uncertainty, not a promise. How far a forecast can be trusted is shown by its out-of-sample skill against the random walk.

## Demand elasticity
Price and quantity are determined together, so a plain regression (OLS) of quantity on price is typically biased toward zero. A causal estimate needs an instrument, such as a supply shock, and uses two stage least squares.
On live data without an instrument the page shows the OLS number and labels it as likely biased.

## Anomaly screening
Trades are screened with transparent rules and an Isolation Forest, and ranked by a combined score. An anomaly is an investigation signal, not proof of fraud: every flagged trade has an ordinary explanation to rule out first.
Planted wash trades, off-market prints and bursts are used to grade the screening on simulated data.

## Execution advice
Buy now, buy in instalments or wait is chosen by the mean cost plus a risk aversion weight times the extra cost in the worst five percent of simulated paths (CVaR). It is advice only and nothing is executed.
In a backtest the advice only beat waiting when risk aversion was zero, so treat it with caution.

## Volatility regimes
The calm versus turbulent regime label is a rough guide. On simulated data it was no better than always answering calm.
