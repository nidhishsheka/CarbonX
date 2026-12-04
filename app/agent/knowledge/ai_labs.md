# Causal and neural labs

## Causal analysis
The causal lab estimates what a plant upgrade really did to emissions rather than what merely correlates with it. It uses a causal diagram, propensity score methods, staggered difference in differences with event studies,
heterogeneous effects, and an E-value to say how strong an unmeasured confounder would have to be. Estimates are checked against planted truth on simulated data.

## Neural forecasting lab
LSTM, GRU and a Temporal Fusion style network written from scratch are compared with a linear ridge baseline using a rolling-origin backtest. On the synthetic data the neural models tied the linear baseline and beat naive baselines.
Deep models earn their place only where there is structure a linear model cannot represent.

## Synthetic data
The simulators build synthetic (simulated, not real) data so that methods can be graded against a known answer. Results on synthetic data show what the methods can do when the world looks like the simulator, not real-world performance.
