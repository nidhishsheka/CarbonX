# CarbonX

Carbon emission tracking + carbon-credit marketplace (Flask, SQLite, scikit-learn).

## Run locally
```bash
python3 -m pip install -r requirements.txt   # use `python3 -m pip` if `pip` is not found (macOS)
python3 data/seed.py --demo        # builds cc.db; prints a one-time admin password
python3 wsgi.py                   # http://127.0.0.1:5000
```
Set `ADMIN_USERNAME` / `ADMIN_PASSWORD` before seeding to choose admin credentials.

## Production
`SECRET_KEY` is required (the app refuses to start without it): `SECRET_KEY=... gunicorn wsgi:app`.
Set `CARBONX_HTTPS=1` behind HTTPS so session cookies are `Secure`.

## Roles
- **admin** – can act for any establishment, record direct ledger trades, manage users at `/admin/users`.
- **company** – signs up at `/signup`, registers (or is linked to) one establishment, and can only
  record activity, list and buy credits **as that establishment** (enforced server-side).

## Trading engine
Listings are **asks**; **bids** are standing buy offers. Matching is price-time priority and trades
execute at the resting order's price (a bid never pays more than its max, an ask never sells below its price).
- Every state change runs in one `BEGIN IMMEDIATE` transaction, so concurrent buyers can't oversell a listing.
- Listing credits are *reserved* in the seller's wallet until sold or cancelled.
- Credits are conserved: trading only moves them between wallets. `app/services/integrity.py` checks this
  (reservations == active listings, both ledger legs per trade, no negative balances); the tests run it after every operation.
- Not modelled yet: cash balances (bids don't escrow money).

## AI / ML
`/outlook` shows three things, each stating how much data it rests on:
- **Price forecast** (next trading day). One shared feature builder feeds both training and the live query, so they can't
  disagree. Quality is measured by walk-forward backtest, and the model is only shown if it beats the naive
  "tomorrow = today" forecast by at least 5%; otherwise the last price is shown and the page says so. Needs 17+ trading days.
- **Emission forecast** per establishment: linear trend with an 80% prediction interval (needs 3+ periods in `YYYY` or
  `YYYY-MM` format) and the projected month/year the establishment crosses its allowed limit.
- **Demand vs supply**: credits needed to cover projected shortfalls vs credits listed for sale. Step 5's pricing engine will use this.

### Simulated history (for demos and development)
```bash
python3 data/simulate.py                    # writes cc_sim.db; your cc.db is never touched
CARBONX_DB=cc_sim.db python3 wsgi.py
```
This runs ~60 trading days and 18 months of emissions through the real trading engine. **It is synthetic** - forecasts built on it
demonstrate the pipeline, not real-market performance.

## Reference price
`/trade` and `/outlook` show an advisory **reference price** (`app/services/pricing.py`):
`anchor x (1 + pressure) x (1 + forecast pull)`. The anchor is the volume-weighted average of the last 20 trades (or the bid/ask midpoint
if there are none). Pressure (credits needed vs credits listed) moves it by at most +/-10%; the price forecast can move it by at most +/-5%
and only if it beat its naive baseline in backtesting. Every component is shown, with a confidence level and a staleness warning.
The weights are judgement calls, not fitted values (there is not enough history to calibrate them). It never forces a trade.
JSON: `GET /api/v1/pricing/reference` (login required).

## Trade ledger (tamper-evident)
Each trade is appended to a hash chain (`Trade_Block`) in the same database transaction as the trade itself. `/ledger` and
`GET /api/v1/ledger/verify` re-derive every hash **and** compare each block with the live transaction row, so edits, deletions,
reordering and unledgered trades are all detected. Trades that pre-date the ledger are marked `backfill`.
Limit: someone with full database write access could rebuild the chain; save the head hash somewhere else to defeat that.

## Phase 1 - the carbon accounting engine, operational data, and a factory simulator with ground truth

**Emission Calculation Engine** (`app/twin/`). One pure, deterministic module with two directions:
`emissions(activity, plant)` turns what a plant consumed into kg CO2e by source and by GHG scope (scope 1 fuel + process, scope 2 purchased
electricity with market-based renewable accounting, scope 3 materials + waste); `expected_activity(drivers, plant)` is the physics model that predicts
consumption from operating conditions (utilisation with a partial-load penalty, idle base load, cooling load, equipment age, management quality,
automation) and accepts scenario levers (renewable share, electricity / fuel efficiency, process savings). Emissions are **never stored**; they are always
computed, so there is exactly one definition. All factors are illustrative defaults (rounded IPCC fuel factors, order-of-magnitude sector intensities)
and live in `app/twin/specs.py`: replace them with audited values before regulatory use.
- `/calculator` and `POST /api/v1/calculate-emission` expose it: *from activity data* or *from operating conditions*, with a scenario comparison.
- `/operations` and `/api/v1/operations`, `/api/v1/plant-profile`: a plant profile plus monthly production / energy / materials / waste, with the computed
  breakdown. A company can only touch its own establishment.

**Factory simulator with ground truth** (`data/simulate_ops.py`).
```bash
python3 data/simulate_ops.py --out cc_lab.db --plants 120 --months 48 --seed 1
python3 data/simulate.py --plants 60            # exchange simulation + factory population in one database
```
A synthetic population whose real cause-and-effect structure is *known and recorded* (`Sim_*` tables), so later phases can be graded instead of trusted.
Plant age, management quality, size and utilisation drive both energy intensity and whether a plant adopts renewable electricity, so adopters look greener
before they adopt. Measured over 12 populations of 200 plants: the true effect on adopters averages -10%; adopters are already ~4% greener in year one; a naive
adopter-vs-non-adopter comparison reports about -15% (1.2x to 2.1x too large). Knobs: `--hidden-confounding` (an unobserved factor that defeats matching) and
`--pretrend-violation` (breaks difference-in-differences). Everything is synthetic, and models must never read the `Sim_*` tables as features.

## Phase 2 - the Carbon Intelligence Engine (`app/intelligence/`)
Predicts what a plant *should* emit from its operating conditions, then compares with what it did.
- **Models**: linear, random forest, XGBoost, LightGBM, CatBoost (each used only if installed), reference points (persistence, sector median, exact physics) and **hybrids**: the twin's physics as a prior plus a learned residual. Pure tree models overfit with ~50-120 plants; a physics prior (even 10-30% wrong) fixes unseen-plant (cold-start) error.
- **Evaluation**: chronological backtests (never a random split) and cold-start (held-out plants); `data/simulate_ops.py --degraded N` plants known excess emissions so detection is scored against truth.
- **Uncertainty**: split-conformal and quantile intervals; a non-negative stacked ensemble.
- **Monitoring**: rolling-origin expected emissions per plant; a plant is flagged only for a sustained, material (>=8%) and statistically clear excess; flagged months are quarantined from later training so drift cannot teach the model that drift is normal.
- Measured on simulated data: all planted drifts detected (median delay 2 months), no false alarms on healthy plants, while a naive no-ML detector raised false alarms in three sectors. Drifts under ~8% are not detectable by either. Interval coverage is ~76% against an 80% target. **All of this is synthetic: it shows the pipeline works, not real-world performance.**

## Phase 3 - explainable AI (`app/intelligence/explain.py`, page `/insight`, API `/api/v1/insight`)
Answers: *why did emissions change, which variable did it, what can be changed, how reliable is this?*
- **Exact grouped Shapley values**: inputs are grouped into 9 interpretable groups (production & load, hours, temperature, season, renewables, age, automation & management, grid, sector & fuel) so all 512 coalitions are enumerated, not sampled. Efficiency holds to machine precision, and results are cross-checked against the reference `shap` package (TreeExplainer, interventional) in the tests.
- **Change attribution**: the change between two months splits exactly across the groups, plus an explicit *not explained by operating conditions* line; in kg via the log-mean (LMDI) split so the parts sum to the real difference.
- **Permutation importance** (groups shuffled as a unit, held-out months), **partial dependence / ICE**, **counterfactuals** (cheapest 1-2 actionable levers that reach a target, exhaustively evaluated within realistic bounds; reports the best achievable if the target is impossible), and **reliability** (out-of-range inputs, model disagreement, attribution stability).
- The benchmark on the page is fitted on the *other* plants (leave-one-plant-out), enforced by a test.
- Limits: attributions describe the *model*. Counterfactuals are causal only as far as the model captured the physics; effort weights are illustrative. Phase 5 tests causal claims against simulator ground truth.

## Phase 4 - digital twin and optimisation (`app/twin/scenario.py`, `app/optim/`, page `/twin`)
- **What-if engine**: the physics forward model is calibrated to each plant with one number (`k`, solved so the twin reproduces the plant's recorded emissions), then reruns the plant's own baseline months with changes applied (renewables, efficiency, fuel switch, automation, management, grid factor, production, hours, temperature). Percent changes compare the twin with itself, so calibration error cancels; they are applied to the recorded emissions. The calibration error is shown as the error bar.
- **Checked against the simulator's truth**: calibrated on the year before a renewable agreement, the twin forecast the year after (with that year's own production, weather and new share) with median error ~0.5%, against ~10% for "assume nothing changes". Synthetic data; it validates the machinery, not real plants.
- **Decision support**: interventions form groups (renewable supply, electricity efficiency, ...); a plan picks at most one level per group, so the whole space (a few thousand plans) is enumerable and gives the TRUE optimum and Pareto front. Everything else is graded against it: **MILP** (HiGHS; assumes savings add, then is re-scored on the real twin and the overlap error is reported), **LP relaxation** bound, **genetic algorithm**, **particle swarm**, **NSGA-II** multi-objective, and a **multi-year roadmap MILP** over (option, install-year) under yearly cash budgets.
- **Measured (6 plants x 5 budgets x 3 seeds)**: GA exact in 100% of runs; PSO exact in 88% (worst case 4.7% above optimum: a heuristic cannot tell you when it missed); MILP plans within ~8% of optimal (its additive savings always overstate); NSGA-II covers >99.99% of the exact front. Budgets are enforced by greedy repair and seeding with single-option plans; random repair, and greedy-only without seeding, each failed in a specific case that is now a regression test.
- **Costs are illustrative assumptions** scaled to plant size (not market data) and every group can be re-priced with `cost_multipliers`. Budgets limit SPEND, so every option costs >= 0 and energy-bill savings are reported separately. The optimiser budgets *annualised* spend; the roadmap budgets *cash per year*, so a large capital item can fit one and not the other. Biomass counts as ~0 operational CO2 under biogenic accounting, so switching to it looks very strong: check supply and sustainability separately.
- API: `GET /api/v1/twin/baseline`, `POST /api/v1/twin/scenarios`, `POST /api/v1/optimize`.

## Phase 5 - causal AI (`app/causal/`, page `/causal` for administrators, API `/api/v1/causal`)
Prediction says what goes with what; this phase asks whether adopting renewable electricity *caused* a plant's emissions intensity to fall, by how much, and for whom. Observable tables only: the `Sim_*` truth is read by `app/causal/evaluation.py` alone (a test enforces it, and another deletes every `Sim_*` row and checks the study is unchanged).
- `dag.py` causal graphs from first principles: acyclicity, d-separation (moralised ancestral graph, cross-checked against brute-force path enumeration over every conditioning set), the backdoor criterion, every minimal valid adjustment set, mediators, plain-language explanations, SVG drawing. Add an unobserved skill variable and the graph proves no valid observed adjustment set exists.
- `estimators.py` naive, regression, outcome-model imputation, propensity matching (caliper, with replacement), IPW, cross-fitted AIPW; balance (SMD), overlap, E-value, stratified bootstrap that re-fits everything.
- `did.py` staggered difference-in-differences: group-time effects against never-adopters, event study, placebo window, pre-trend slope test, linear pre-trend adjustment, and TWFE for contrast.
- `hte.py` who benefits most: cross-fitted doubly robust (DR-learner) pseudo-outcomes, forest final stage, calibration (best-linear-predictor) test, permutation importances. This is the DR-learner, not Athey-Wager's causal forest.
- Measured on the simulator (the truth is known): a naive comparison overstates the reduction by 0.12-0.25 log points; AIPW and DiD recover it (bias <0.03 and <0.01). With hidden operator skill, every covariate-adjustment method overstates by 0.06-0.15 and DiD stays within 0.01; adding the plant's own pre-adoption intensity as a proxy removes most of it. With a pre-adoption trend, plain DiD is biased by ~0.03, the placebo and slope tests flag it, and the linear adjustment repairs it.
- Not claimed: these results show the pipeline works on a world built to satisfy (or violate) known assumptions, not that the effect on real plants is any particular number. Unobserved confounding cannot be tested, only argued about and bounded.

## Phase 6 - neural forecasting lab (`app/neural/`, page `/neural` for administrators, API `/api/v1/neural`)
Question: can an LSTM, a GRU or a Temporal-Fusion-style network forecast a plant's next-month emissions better than a linear model?
- **Written from scratch on NumPy** (no PyTorch/TensorFlow, so no new dependency): a reverse-mode autograd engine (`autograd.py`), LSTM and GRU
  cells, a TFT-lite (variable-selection network, gated residual blocks, LSTM encoder, attention, 10/50/90% quantile heads), Adam, gradient clipping,
  early stopping. Every operation and every parameter's gradient is checked against finite differences in the tests.
- **Task**: a 12-month window of operating history plus what a planner knows in advance (calendar, planned utilisation, plant traits) -> next month's
  change in log regulated emissions. Actual next-month production and weather are excluded on purpose.
- **Evaluation**: rolling-origin backtest (3 folds x 6 test months, a later 6-month validation block for early stopping). Scalers, the ridge penalty
  and early stopping only see earlier blocks (tested with a spy and by corrupting the future). Baselines: persistence, seasonal-naive, ridge.
  Errors are compared month by month with a Diebold-Mariano style t statistic. A scaling study repeats the comparison with more plants.
- **Runs in the background** (`POST /neural/run`, or `python -m app.neural.run --db cc.db --preset full`); results are cached beside the database
  and the page says when the data has changed since.

**What it found** (120 synthetic plants, 48 months, 3 folds, 2 seeds; error = MAE of the change in log emissions):
ridge 0.0457, GRU 0.0459, TFT-lite 0.0459, LSTM 0.0461, seasonal-naive 0.0783, persistence 0.139. The neural models beat the naive baselines by a lot and
**tie** the linear model (DM t between -0.2 and -0.6 against ridge, i.e. not distinguishable, with the linear model nominally ahead). That is the honest
result for data whose truth is largely log-linear: deep models earn their place only where there is structure a linear model cannot represent. The
gap narrows as plants are added, but 80 plants was not enough to close it. The TFT-lite 80% interval covered 77% of test months.

Limits: synthetic data only; TFT-lite is the idea, not the published architecture; the from-scratch engine is slow (about 90 s for the full preset)
and small by design; 18 pooled test months is a thin base for significance.

## Phase 7 - intelligent market (`app/market/`, pages `/market-intel` and `/market-intel/lab`, Dutch auctions, API `/api/v1/market-intel`, `/api/v1/auctions`)
- **Simulated market with planted truth** (`app/market/sim.py`, `python data/simulate_market.py`): 24 "Sim Trader" establishments, ~4,400 trades over
  720 days with a seasonal fair value, regime-switching volatility, a true demand elasticity (-1.2), a supply-shock instrument, and planted manipulation
  (wash trades, off-market prints, bursts). Loaded through the real tables and the tamper-evident ledger; wallets equal opening balance + net flow.
- **Price model**: ridge return forecast, gated by walk-forward skill against a random walk (no skill => no drift claimed), volatility-scaled interval.
- **Demand elasticity**: OLS vs 2SLS with the supply shock as instrument, HC1 errors, first-stage F. On live data only OLS is possible and the page
  says it is likely biased.
- **Anomaly screening**: causal features (price/size deviation vs the previous 25 trades, reverse flow, pair density, daily activity, partner share),
  transparent rules + Isolation Forest, graded by AUC / precision at a review budget / recall by planted kind. "An anomaly is an investigation
  signal, not proof of fraud."
- **Execution advice**: direct multi-horizon models with out-of-sample skill gating, simulated price paths, buy-now / instalments / wait chosen
  by mean + lambda x (CVaR95 - mean); backtested using only data before each decision date. Advice only: nothing is executed.
- **Portfolio**: FIFO cost, realised/unrealised P&L, historical (volatility-filtered) VaR and expected shortfall.
- **Dutch auctions** (`Credit_Auction`, `services/auction.py`): linear price clock to a reserve, credits reserved from the seller's wallet, partial fills
  at the clock price, expiry/cancel release, same atomic transfer and ledger as normal trades. The integrity check now counts auction reservations.

**What the lab found** (seed 0): forecast skill +8.2% over the random walk (direction right 66%); OLS elasticity -0.80 vs truth -1.20, 2SLS -1.39 +/- 0.15
(first-stage F 78); anomaly AUC 0.977 (wash 0.91, spike 0.76, burst 0.60 recall at a 6% review budget; the Isolation Forest alone has slightly better
precision than the ensemble); revenue equivalence confirmed by Monte Carlo (0.666 vs theory 0.667), and a Dutch clock whose bidders don't shade
overpays. **Negative results, kept on the page**: the volatility-regime classifier is no better than answering "calm" (61% vs 61%), and the execution
advice only beats waiting when risk aversion is 0 (-1.75% cost); at 0.25 it is +0.47% worse and at 0.5 it just buys now (+1.41%), 26 decisions.

Limits: synthetic data only, so these numbers show what the methods do when the world looks like the simulator; the lab is graded on one seed;
no live exchange data; auctions are not wired to payments (the platform tracks credits, not cash).

### One database with everything
`python data/simulate_all.py --out cc_full.db --plants 120 --days 720 --force --admin-password "a-password-12+"` builds the plant fleet (Operations,
Intelligence, Twin, Causal, Neural, Risk) and the simulated market (Market AI, Trading, Ledger, auctions) in one file. The original hand-entered
Emissions page (Activity records) is only populated by the demo seed; add `--with-demo` to load it into the same database.

## Phase 8 - Carbon Intelligence Agent (`app/agent/`, page `/agent`, API `/api/v1/agent`)

A question-answering agent that can read the platform on a person's behalf. The design rule is that **the model never touches the database**:

- **Typed tools, not SQL.** `app/agent/tools.py` is a registry of 14 read-only tools (wallet, emissions, risk score, portfolio, own trades, execution advice, market snapshot, listings, auctions, knowledge search, and for administrators anomalies, ledger status, establishment list, platform risk). Arguments are validated against a schema: unknown keys, wrong types, out-of-range values, NaN and infinity are rejected.
- **Permissions live in the tool layer**, decided from the signed-in principal and never from anything the model says. A company is pinned to its own establishment; naming another establishment is denied (and audited). Admin tools are not shown to companies and are refused if called anyway. Unlinked or unknown roles get nothing.
- **Everything is audited** in `Agent_Audit`: each question, each tool call, each denial (`GET /api/v1/agent/audit`, administrators only).
- **Untrusted text is sanitised.** Establishment names and documentation come from data; control and markup characters are stripped and length capped before text reaches a model or a page. The system prompt tells the model that tool output is data, not instructions.
- **Grounding check.** After an answer is written, every figure in it must appear in a tool result (to the precision stated, with percent/fraction matching) or in the question; otherwise the answer carries a visible warning and `grounded` is false. Integers 0-10 and dates are exempt, so the check cannot catch a wrong small count.
- **Retrieval (RAG)** is BM25 written from scratch over the curated notes in `app/agent/knowledge/` plus the README, with stemming, heading boost and a coverage rule so that out-of-scope questions retrieve nothing rather than the nearest paragraph.
- **Two engines.** With no key the *offline planner* (ordered rules, `planner.py`) picks the tools and composes the answer from templates. With `ANTHROPIC_API_KEY` set (and `pip install anthropic`, an optional dependency not in requirements.txt) a tool-use loop drives the model; limits are 6 steps and 8 tool calls per question, 500-character questions, 30 questions per user per hour. If the model call fails the question is answered by the offline planner. `AGENT_ENGINE=offline` forces the planner; `AGENT_MODEL` picks the model.

`python -m app.agent.eval` prints routing accuracy and retrieval quality.

**What is and is not verified**
- The live-model path has **never been run against the real API** (no key during development). The loop around it is tested with scripted clients, including hostile ones that request another company's data, admin tools, invented tools such as `run_sql`, smuggled arguments, endless tool calls and fabricated numbers.
- Routing 40/40 and retrieval hit@1 92% / hit@3 100% are measured on questions written by the same author as the rules: an upper bound, not a generalisation estimate.
- Offline answers are templates, not reasoning; they are correct on what they cover and say so when they cannot answer.
- The agent is advice-only. It cannot list, bid, trade or edit anything.

## Phase 9 - platform layer (`app/platform/`; pages `/keys`, `/notifications`, `/audit`; API `/api/v1/auth`, `/keys`, `/notifications`, `/webhooks`, `/events`, `/audit`)

**Credentials.** API keys (`cx_<prefix>_<secret>`) are created by a signed-in user, shown once, and stored only as a SHA-256 hash. A key acts as its user and can never do more: scopes (`read`, `write`, `agent`, `admin`) are cut down to what the user's *current* role allows, and role and establishment are re-read from the database on every request, so demoting a user or revoking a key takes effect on the next call. A key can be exchanged at `POST /api/v1/auth/token` for a 15-minute bearer token (HS256 JWT, **written from scratch** in `tokens.py`: algorithm pinned, signature checked before claims, exp/nbf/iss/aud required, key rotation supported). Tokens carry only a key id and can only narrow its scopes. Keys and webhooks can only be managed from a browser session, so a stolen key cannot mint more keys.

**Gateway (`gateway.py`).** On `/api/` an explicit credential is the only identity considered (a bad one is a 401, never a fall-back to the session cookie, which is what makes skipping CSRF for such requests safe); API credentials are refused on non-API paths; failed credential attempts are throttled per IP *before* verification. A DB-backed token bucket (`ratelimit.py`) limits each key (its own `rate_per_min`), each session user and each anonymous IP, with `X-RateLimit-*` and `Retry-After` headers. Limit: every limited request writes to SQLite, so this is right for this scale and runs unchanged on PostgreSQL (Phase 11), under a per-bucket advisory lock.

**Events.** `emit()` writes into `Event_Outbox` *inside the same transaction* as the cause (trades in `_transfer`, auctions at creation); monitors add risk-band changes, new limit breaches and ledger failures (`monitor.py`, announced only on a change, baseline first). A `Dispatcher` gives every consumer its own cursor, retries with exponential back-off, dead-letters after `max_attempts`, and keeps order. Database consumers (notifications) are transactional and effectively-once; network consumers (webhooks, Kafka) are at-least-once and carry a unique `uid`. A Kafka adapter is included (`KafkaForwarder`, `KAFKA_BOOTSTRAP`, optional `kafka-python`).

**Notifications and webhooks (`notify.py`).** In-app notifications go to the right users only, with per-kind mute preferences. Webhooks are tenant-scoped (an endpoint only receives events that concern its establishment), signed `v1=HMAC_SHA256(secret, "<timestamp>.<body>")` with a replay window helper for receivers, never follow redirects, and are protected against SSRF: https only, no credentials in the URL, every resolved address must be public, checked at registration and again at send time with the connection pinned to the vetted address.

**Verifiable audit reports (`audit.py`).** `GET /api/v1/audit/report` returns a PDF (or JSON) of every ledgered trade of an establishment in a period. Records are the ledger blocks themselves, placed in an RFC 6962 Merkle tree; the root, ledger head and a chain check are signed with Ed25519 (key derived from `SECRET_KEY`, public key at `/api/v1/audit/public-key`; HMAC fallback if `cryptography` is missing). The signed manifest is embedded in the PDF. `POST /api/v1/audit/verify` accepts the PDF or manifest: anyone can check the signature and supplied records; the owner also gets a comparison with the live ledger. `/api/v1/audit/proof` gives a short inclusion path for a single trade.

**Services.** `create_app(service="api")` serves only the JSON API; `python -m app.platform.worker --db cc.db` runs webhook/Kafka delivery, the monitor and housekeeping. In the default single-process mode, notifications are delivered inline after successful writes.

**What is and is not verified**
- No live network was available: webhook delivery to real HTTPS endpoints, the pinned-TLS connection and a real Kafka broker were **not** exercised (the HTTP path is tested against a loopback server, everything else with injected senders/producers).
- The Ed25519 key lives in the application secret. The report proves the ledger recorded these trades and has not been altered since; it does not prove the trades are economically genuine, and the printed PDF table is covered only through each row's leaf hash. Anchoring the root on a public chain is Phase 10.
- Webhook secrets are stored in the database in clear (needed to sign); encrypting them at rest belongs with the PostgreSQL port.
- `docker-compose.yml`/`Procfile` are provided for the three-process layout but were not run.

## Phase 10 - ledger anchoring (`contracts/CarbonXAnchor.sol`, `app/chain/`; page `/anchors`; API `/api/v1/anchors`; CLI `python -m app.chain`)

The trade ledger is hash-chained, but whoever can write to the database can rewrite *every* block and recompute *every* hash, and the chain check still passes. Anchoring closes that gap: a 32-byte commitment (the RFC 6962 Merkle root over blocks 1..N, the hash of block N, N, and the count) is written to a smart contract on an Ethereum-compatible chain, where the operator cannot edit it. Afterwards the database either still hashes to what was pinned or it does not.

* **The contract** (`contracts/CarbonXAnchor.sol`, Solidity 0.8.28, compiled artefact in `contracts/build/`, rebuild with `npm i solc@0.8.28 && node contracts/compile.js`): append-only; publishers may add anchors, only the owner manages publishers; heads and counts must strictly increase; each anchor extends a keccak hash chain; custom errors; pause; two-step ownership transfer. No upgrade proxy, no way to edit or delete an anchor.
* **Never anchors a bad ledger**, and refuses to anchor on top of a database that no longer matches the previous anchor.
* **Crash-safe life cycle** (`preparing -> submitted -> confirmed`, or `orphaned` / `failed`): a row is written before the transaction is sent and every transition is decided by asking the chain what is actually there. Dropped transactions, reorgs, a node that dies mid-send, two processes racing, and a database restored from backup (anchors are re-adopted from the chain) are all handled and tested.
* **Forensics.** `verify` names the block range of a change: an anchor that no longer matches, preceded by one that still does, brackets the edit to `(last good head, first bad head]`.
* **Proofs.** `GET /api/v1/anchors/proof?block_id=N` returns a log-sized Merkle path; anyone can check it against the contract with `python -m app.chain check-proof proof.json`, with no access to this database. A company only receives proofs for its own trades.
* **Worker.** With `CARBONX_CHAIN_RPC` and `CARBONX_CHAIN_CONTRACT` set, `python -m app.platform.worker` anchors when 25 new blocks exist or an hour has passed (`CARBONX_ANCHOR_MIN_BLOCKS`, `_MIN_INTERVAL`, `_CONFIRMATIONS`), announces confirmations (`ledger.anchored`) and raises one alarm per incident (`ledger.anchor_mismatch`) through the Phase 9 notifications and webhooks.

Try it with no blockchain at all - the demo rewrites a block on a *copy* of your database and shows the ledger's own check passing while the anchors catch it:

```bash
python -m app.chain demo --db cc.db
```

Against a real node (a local dev chain first):

```bash
pip install -r requirements-chain.txt            # web3 (optional dependency)
npm i -g ganache && ganache --wallet.deterministic &    # or anvil / hardhat node
export CARBONX_CHAIN_PRIVATE_KEY=0x4f3edf983ac636a65a842ce7c78d9aa706d3b113bce9c46f30d7d21715b23b1d   # ganache's public dev key: NEVER use it on a real network
python -m app.chain deploy --rpc http://127.0.0.1:8545          # prints the two export lines to copy
export CARBONX_ANCHOR_CONFIRMATIONS=1                           # a dev chain only mines when you send something
python -m app.chain anchor --db cc.db --force && python -m app.chain verify --db cc.db
```

Honest limits. The web page's "Anchor now" button only works where a signing key is available (normally the worker). An anchor proves the ledger has not changed *since it was pinned*; it says nothing about trades that were false when they were made, and a change after the last anchor is only caught by the ledger's own chain check until the next anchor. The signing key is read from the environment (`CARBONX_CHAIN_PRIVATE_KEY`) and held in worker memory: use a dedicated low-balance key and have the contract owner (a different key, ideally a hardware wallet or multisig) authorise it with `setPublisher`. The contract has not been audited. Testnet or mainnet deployment, gas costs and RPC provider outages are yours to manage. `tests/test_chain_conformance.py` runs random operation sequences against the real contract (ganache) and the pure-Python mirror (`SimBackend`) and requires identical results; the rest of the logic is tested against the mirror so that reorgs and outages can be provoked.

## Phase 11 - PostgreSQL (`app/dialect/`, `data/migrate_to_postgres.py`, `DEPLOY.md`)
The same code now runs on SQLite or PostgreSQL; a `postgresql://` URL in `CARBONX_DB` / `DATABASE_URL` selects the second.
* **`app/dialect/translate.py`** is a tokenizer-based SQL translator, not a regex pass. It only touches word and punctuation tokens (never string
  literals or comments) and parses function calls with balanced parentheses. It maps `?`, `datetime()/date()/strftime()` (with `'now'`, modifiers,
  `'unixepoch'`), two-argument `MAX/MIN`, `ROUND`, `IFNULL`, `INSTR`, `LIKE`, `GLOB`, `REAL`, `INSERT OR IGNORE`, autoincrement keys,
  `COLLATE NOCASE` and `DROP TRIGGER`. What it cannot translate faithfully (`INSERT OR REPLACE`, `CREATE TRIGGER`, unknown date modifiers) it
  **refuses loudly** instead of guessing.
* **`app/dialect/pg.py`** wraps psycopg 3 in the `sqlite3` API the app already uses: implicit transactions, `lastrowid`, case-insensitive
  row names, `PRAGMA table_info`, `executescript`. `BEGIN IMMEDIATE` becomes `begin_write(name)`: a named advisory lock with a timeout.
  The connection pool is keyed by process id, so a forked gunicorn worker never reuses its parent's socket.
* **Triggers** (emission, wallet, credit, ledger append-only) are hand-written plpgsql in `app/dialect/pgschema.py`; the schema is fingerprinted and
  migrations are skipped when current, guarded by an advisory lock so five processes can boot at once.
* **Proof of equivalence.** The whole test-suite runs on both engines (a test-only layer gives every test its own throw-away PostgreSQL
  database), plus 73 translator tests, 43 wrapper tests, and 4 PostgreSQL operations tests (seed cleanup, concurrent migration, SQLite-to-PostgreSQL
  migration, backup/restore). The migration tool re-hashes the ledger and checks the **head hash and Merkle root are identical** across engines.
  Translator mutation testing found a real bug (`GLOB [!x]` negated on PostgreSQL but not in SQLite); it is fixed and now checked against SQLite
  itself on both engines.
* **Limits, honestly.** Not deployed to a real cloud account; not run under Docker; connection pooling and fork-safety under real gunicorn
  load were reasoned about and unit-tested but not load-tested; remote-database latency was not measured. `DEPLOY.md` section 7 lists the behaviour
  differences between the engines (row order, NULL handling in `GREATEST`, rounding, implicit-versus-explicit write locking).

## Phase 12 - trust layer (`docs/ACCOUNTING_AUDIT.md`)
Triggered by an external review: the computed "carbon credit" was really an allowance surplus, and two accounting pipelines shared no data.
* **Allowance surplus, not offsets.** The report page says so. A tradable credit needs a methodology, verification and issuance (below).
* **`Emission_Calc` (`app/services/emission_calc.py`, page `/accounting`, API `/api/v1/accounting/*`).** One lineage record per emission figure from either
  pipeline: factor and its location, methodology version, scope, provenance (`reported`/`metered`/`simulated`), verification status and an input hash.
  `verify` re-derives everything and reports drift; a recalculated figure loses its approval; `reconcile` shows where legacy and twin disagree (they still do).
* **MRV-lite.** Evidence is attached to a figure by SHA-256 only (the file itself is not stored). Reviews go in an append-only `Calc_Review` log that
  records the input hash seen at review time, so a figure that changes after review stops counting as verified. Verification needs evidence, a reviewer
  who did not supply it, and a written note when the figure is more than 3x the establishment's own median for that item (`/api/v1/accounting/anomalies`).
* **Credit lifecycle (`app/services/credits.py`, API `/api/v1/credits/*`).** Issuance = request -> approval by a *different* administrator (a DB CHECK, not just
  code) -> a batch with a contiguous serial range (1 unit = 1 tCO2e, whole tonnes). Holdings are immutable serial ranges; transfers and retirements supersede
  and split them; every change is a hash-chained `Credit_Event`. A *verified* batch needs every scope 1+2 record of the vintage year effectively verified,
  none simulated, and a quantity within the floor of the allowance surplus still unissued. `simulated` and `legacy_opening` sources are labelled and never pass as verified.
  `verify()` re-derives six invariants (chain, disjoint batches, partitioned holdings, replayed balances, request match, retirements).
* **Commitments (`app/services/credit_audit.py`).** A Merkle root over the credit events (inclusion proofs at `/api/v1/credits/proof`), an informational root over
  the calculation table, and a combined digest stored in the append-only `Integrity_Checkpoint`. Publish that digest somewhere you do not control to make it meaningful.
* **The market and the lifecycle are one system (wallet integration).** Every trade settles by moving serial ranges in the SAME transaction as the trade
  record (`credits.transfer(..., nested=True)`; lock order `ledger` then `lifecycle`), and a failed settlement leaves neither. `Credit_Wallet` is only a
  **projection**: `available_credit` = units held, `generated_credit` = units issued to the establishment, `reserved_credit` = units locked behind open
  listings and auctions (those cannot be retired). `credits.verify()` flags any wallet that disagrees with the holdings, and `integrity.check_invariants` runs it.
  The allowance-surplus trigger no longer mints anything. Credits trade in **whole tonnes** (forms, API and engine refuse fractions). Balances that existed
  before are adopted once as `legacy_opening` batches (fractions below one tonne are dropped; open fractional orders are cancelled). The simulators issue
  `simulated` batches; the simulated trade tape is a recorded history and is not replayed as serial transfers.
* **Not done, on purpose:** lifecycle commitments are not anchored on-chain (the deployed contract anchors one stream); no official emission-factor
  database (source and licence unverified); no escrow or cash settlement; evidence files are not stored; a verified batch's link to a *specific*
  plant's emissions is by hash of the records, not a registry.
* Docker: `--build-arg WITH_CHAIN=1` installs web3 for real-chain anchoring.
* Limits: factors are illustrative, not an official inventory; nothing here is a certified methodology.

## Phase 13 - design system and interface (`/design`)
* **One idea: trust is a texture.** Solid = verified, hatched = simulated, dotted = legacy opening, split box = retired. The same marks appear on badges, table rows,
  the Home overview and the **serial ribbon** (one batch drawn to scale, split into its serial ranges). `/design` shows every token and component, in both themes.
* **Tokens and type** (`app/static/style.css`): indigo ink on cool paper, one action colour, status colours only for status, a real dark theme (system or manual),
  Literata for headings and figures, Hanken Grotesk for the interface, both self-hosted with their OFL licences in `app/static/fonts/`. Charts follow the tokens too (`chart-theme.js`).
* **Shell:** a grouped left rail replaces the 22-link row (slide-out menu on phones), skip link, landmarks, `aria-current`, visible focus, reduced-motion, print styles.
* **New pages:** `/credits` (holdings, ribbons, issuance with plain-language blockers, four-eyes approval, retirement, history) and `/integrity` (re-check, fingerprint, checkpoints).
  Home now answers "where do the credits come from, and what needs attention?".
* **Accessibility pass:** 33 form fields that had no associated label were linked, the rest named; a test scans 28 pages for unlabelled fields, heading order,
  duplicate ids and unnamed buttons. No page overflows sideways at 390 px (checked in a headless browser; that check is not part of the test suite).
* Old class names still work, so unchanged pages inherit the new look; a test fails if a template uses a class the stylesheet no longer knows.
* Not done: the Accounting page still uses the older layout for its evidence/review actions (JSON API only); colour-contrast was designed to 4.5:1 but not machine-audited;
  the headless-browser screenshots were taken in Chromium only.

## Risk score and alerts (`/risk`)
- **Alerts** (`app/services/anomaly.py`): emission readings far from an establishment's own robust trend; trade prices far from the
  recent median; round-trip trades (a wash-trading indicator); bursts; counterparty concentration. Median/MAD rules rather than a
  trained model, because there is too little data to fit one; every alert shows its evidence. They are leads to review, not findings.
  A single round trip is only *low* severity: on a random 8-agent market it happens by chance.
- **Risk score 0-100** (`app/services/risk.py`): five capped components (limit position 35, trajectory 25, volatility 10, coverage 10,
  behaviour 20), always shown with its breakdown. Weights are judgement calls, not fitted values.
- Alerts name other companies, so they are **admin-only**; a company sees only its own score and the alerts it is a party to.
  JSON: `/api/v1/risk` (scoped), `/api/v1/alerts` (admin).

## Deploying
### What is and isn't possible for free (checked against Render's docs)
Free Render web services have an **ephemeral filesystem**: the SQLite file is lost on every redeploy, restart and idle spin-down
(~15 min idle, about a minute to wake). Persistent disks need a **paid** instance, attach to one instance, and disable zero-downtime
deploys. Free Render Postgres expires after 30 days. So there are two modes:

**A. Free demo (default in `render.yaml`).** On every start the app rebuilds a *simulated* market (about 4 s) and shows a banner saying so.
Perfect for a portfolio link; nothing a visitor enters survives.
1. Push this folder to a GitHub repository.
2. Render dashboard -> New -> **Blueprint** -> pick the repo. It reads `render.yaml` and asks for `ADMIN_PASSWORD` (12+ characters).
3. Apply. Open the `onrender.com` URL and log in as `admin`.

**B. Persistent (paid plan).** Replace the service in `render.yaml` with the commented "persistent" block (paid plan + 1 GB disk at `/var/data`,
`CARBONX_SEED=empty`). Data then survives deploys. Check Render's pricing page for current prices.

I could not apply `render.yaml` against Render from my environment; the Blueprint preview in the dashboard will flag any field that has changed.

### Docker (any host)
```bash
docker build -t carbonx .
docker run -p 10000:10000 -v carbonx-data:/var/data -e SECRET_KEY=change-me -e ADMIN_PASSWORD=a-long-admin-password -e CARBONX_SEED=empty carbonx
```
(The Dockerfile was not built in my environment, but it runs exactly the `scripts/start.sh` that is tested.)

### Environment variables
| Variable | Meaning |
|---|---|
| `SECRET_KEY` | **Required** in production (signs sessions). Render generates one. |
| `ADMIN_PASSWORD` / `ADMIN_USERNAME` | Admin created on first boot (password 12+ chars). If unset, a random one is printed once in the log. |
| `CARBONX_DB` / `DATABASE_URL` | SQLite file path (`/var/data/cc.db` with a disk, `/tmp/cc.db` for the free demo) **or** a `postgresql://` URL (see `DEPLOY.md`). `CARBONX_DB` wins. |
| `CARBONX_SEED` | First boot only: `empty` (real use), `demo`, or `sim` (simulated market). An existing database is never touched. |
| `CARBONX_HTTPS=1` | Secure cookies + HSTS. Set it when served over HTTPS. |
| `CARBONX_BEHIND_PROXY=1` | Trust ONE proxy's `X-Forwarded-*` (so login throttling sees the real client IP). Never set it without a proxy. |
| `CARBONX_DEMO=1` | Show the "simulated data" banner. |
| `CARBONX_EVIDENCE_DIR` | Where uploaded evidence documents are stored (default: beside the database). |
| `CARBONX_CHAIN_CREDIT_CONTRACT` | Optional second anchor contract for the credit-lifecycle history. |
| `CARBONX_PENALTY_MULTIPLE` | Penalty fee per missing credit, as a multiple of the recent trade price (default 1.5). |
| `WEB_CONCURRENCY`, `GUNICORN_THREADS` | Workers (default 1 on SQLite, 2 on PostgreSQL) and threads (default 4). |

### Security you get
Login throttling (5 failures / 15 min per user+IP, 20 per IP, 50 per user across IPs; signups 10 / hour / IP; stored in the database so it
holds across workers), identical responses for unknown users, security headers (HSTS, no-sniff, frame-deny), `Cache-Control: no-store`
on signed-in pages, CSRF on every form, 1 MB request limit, `/healthz` for the host. Chart.js is vendored (no third-party scripts).

### Backups
```bash
python3 data/backup.py --db /var/data/cc.db        # safe while the app runs; verifies the copy
```
It prints the **trade-ledger head hash**: save it outside the database. Restore = stop the app, copy the backup over the file, start.
Render also snapshots a persistent disk every 24 hours.

### Not done (on purpose)
- **Horizontal scale on SQLite.** A persistent disk can't be shared, so SQLite means one instance. For several, use PostgreSQL (Phase 11, `DEPLOY.md`).
- Transaction/market pages list everything (no pagination yet), and trading pages run the forecast on each load (no cache).

## Report accuracy fix
`Carbon_Report_View` and the credit trigger used to double-count activity for any sector listed twice in `Reduction_Policy`
(and for establishments with two baseline rows). They now use the latest policy/baseline only; existing databases are repaired on startup.
Stored `Carbon_Credit` values recompute on an establishment's next activity entry.

## Layout
```
app/            Flask package (factory, auth, db)
  web/          routes (blueprints)
  services/     business logic
  ml/           feature builder, price + emission forecasts, market outlook
data/           schema, reference + demo SQL, seed.py
tests/          pytest suite (python -m pytest)
```

## Phase 14 - the annual neutrality cycle (`app/services/compliance.py`, page `/compliance`)
The purpose of the platform: every company ends each calendar year carbon neutral, by trading credits where it falls short.
* **Position.** For a year: emissions (scope 1 and 2 figures, rejected ones excluded; legacy activity records if any exist for the year, otherwise operating-month records, so a year is never counted twice) against the **annual allowance** (baseline reduced by the sector policy). A deficit becomes an obligation of `ceil(gap / 1000)` whole credits; a surplus is `floor(-gap / 1000)` credits that may be issued.
* **Surrender.** A company retires credits against the year's remaining obligation (never more than is owed; never credits reserved behind a listing or auction). Each surrender is linked to its retirement and cannot be changed.
* **Deadline.** 30 days after 31 December (`GRACE_DAYS`). Until then a deficit is *open*, afterwards *overdue*.
* **Closing a year** (administrator, only after the deadline) writes one immutable statement per establishment: compliant, not compliant (obligation not covered), or *no report* (no figures is not a way out). Each company is notified. Figures changed after closing are flagged, not rewritten.
* **Carry-forward.** Credits never expire, so a surplus (and every credit bought but not needed) stays held and counts towards the next year; the statement records how many were carried.
* **Issuance now follows the year.** The surplus a vintage can be issued against is that year's allowance less that year's emissions (previously a cumulative all-time figure).
* The account page shows the current year's position; the nav has "Carbon neutrality".

Limits: the platform records and reports compliance but imposes no penalty; there is no JSON API for this yet; the older over-limit alert and risk score still use the cumulative all-time figure; the allowance is the baseline policy already in the platform, not a regulatory cap.

### Phase 15 - nudges (annual figures everywhere, reminders, cover my shortfall)
* The over-limit alert, the risk score's limit position and coverage, and the agent's emission-status tool now use the **annual** position of the year in focus (latest year with figures), not all years added together.
* **Reminders:** the monitor sends a `compliance.reminder` notification to a company still owing credits at 60, 30, 14, 7 and 1 days before the deadline, and once more when overdue (administrators are told of overdue ones). Each milestone is sent once; a covered or closed year sends nothing.
* **Cover my shortfall:** `/compliance` lists the cheapest open listings and running auctions (never your own) that would fill the gap; one button buys them and surrenders the credits. Each purchase is its own atomic trade; if one fails the earlier ones stand and the page says so. Auction prices move, so the price at the moment of purchase applies.
Limits: the trajectory and volatility parts of the risk score and the ML outlook still look at the whole history; the older `/reports` table still shows the cumulative figure.

## Phase 16 - closing the gaps

What was listed as not done, and what was done about each:

| Gap | What changed | What is still true |
|---|---|---|
| Not a certified methodology | `/methodology` (public) states every formula, constant and factor source, and says plainly that the platform is not accredited. Real factors can be loaded with `scripts/import_factors.py` (CSV with source, version, geography; all-or-nothing; old factors stay, inactive). | No standard body has accredited it. The shipped factors are illustrative until you import published ones. |
| Docker/Render unverified | Ran `scripts/start.sh` exactly as the image does: Python 3.12, `requirements-prod.txt` in a clean environment, unprivileged user, gunicorn, Render's environment variables, `X-Forwarded-Proto: https`. Health check, login, 10 pages, the compliance API and an evidence upload/download all passed. | `docker build` itself could not be run here (Docker Hub is blocked from the sandbox). The Dockerfile is unbuilt. gunicorn's control socket logs a harmless permission error when the user has no home directory; the Dockerfile's `app` user has one. |
| Commitments not on chain | Credit-lifecycle events (every issue, transfer, retirement) can be anchored on a second deployment of the same contract: `CARBONX_CHAIN_CREDIT_CONTRACT`, worker anchors it, `/anchors` shows it, `/api/v1/anchors/*?registry=credits`. A rebuilt hash chain is caught. | Needs a deployed contract and a funded key. Tested against the in-memory chain and the contract conformance suite, not a public network. |
| Evidence only as hashes | Upload the document too (`/accounting/<id>/evidence-file`, PDF/PNG/JPEG/text/CSV/Word/Excel, 5 MB). The server hashes it, recognises the type from the bytes, stores it under its hash in `CARBONX_EVIDENCE_DIR` (default: beside the database) and re-hashes on every download. Fingerprint-only evidence still works. | Files live on disk, not in the database: back the directory up with the database. On Render's free tier the disk is wiped on every restart. |
| No penalty | A non-compliant close creates a penalty: surrender the missing credits (`Make good`) and clear a fee (`CARBONX_PENALTY_MULTIPLE` x recent trade price, default 1.5). Until both are done the company cannot list or auction credits; it can still buy. | The platform records the fee and an administrator marks it cleared; it does not collect money. |
| `/reports` and the ML views cumulative | `/report`, the outlook, risk score and audit packet judge the latest year with figures against the annual allowance. The forecast restarts its running total every 1 January (`forecast_series(..., annual=True)`). | Price forecasts and market volatility are about prices, not emissions, and are unchanged. |
| No JSON API for compliance | `GET /api/v1/compliance`, `/compliance/plan`, `/compliance/statements`, `/compliance/penalties`; `POST /compliance/surrender`, `/compliance/cover`, `/compliance/penalties/<id>/make-good`; admin: `POST /compliance/close`, `/compliance/penalties/<id>/fee`. Same scopes and rate limits as the rest. | - |
| Contrast not audited | `python3 scripts/contrast_audit.py` checks every resolvable colour pair in both themes (374 pairs) against WCAG AA; `tests/test_contrast.py` runs it. It found and fixed 16 real failures (dark-mode tooltips and top bar, the amber label colour, hints). | It cannot see colours set by scripts, images, or text over the hatched textures. Look at the pages too. |
| Sample data is simulated | Unchanged on purpose: it is labelled (Simulated provenance, the demo banner). | It is still simulated. |

Anchoring the credit commitments: deploy the contract a second time (same artifact, `python3 -m app.chain deploy --rpc <url>`), set `CARBONX_CHAIN_CREDIT_CONTRACT=<address>`, and keep the worker running.
