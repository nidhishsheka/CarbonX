# CarbonX

<p align="center">
  <strong>Every company leaves a mark on the sky.<br/>CarbonX makes sure it answers for it.</strong>
</p>

<p align="center">
  An AI-powered carbon accounting, compliance, and carbon-credit intelligence platform.
</p>

<p align="center">
  <a href="https://github.com/nidhishsheka/CarbonX">GitHub</a>
  ·
  <a href="https://nidhishsheka.cv">nidhishsheka.cv</a>
</p>

---

```python
# Dear programmer:
# When I wrote this code, only god and // I knew how it worked.
# Now, only god knows it!
# Therefore, if you are trying to optimize
# this routine and it fails (most surely),
# please increase this counter as a
# warning for the next person:

# total hours wasted here = 312

#6174_hn.sheka
```

## The reason this exists

Every chimney. Every truck. Every unit of electricity.

Every one of them leaves a mark.

We call it a **carbon footprint**. We measure it, calculate it, put it into reports, present it in meetings, and sometimes do very little with it. I kept coming back to one question:

**What if measuring emissions was not the end of the responsibility, but the beginning of it?**

That question became CarbonX.

I did not want to build another dashboard that makes environmental responsibility look impressive. I wanted to build a system that gives it consequences — a system where a company's emissions are not just numbers on a screen, but an obligation it must account for.

CarbonX is built around one uncompromising principle:

> **Every company must end every year carbon neutral.**

Not because the interface says so. Not because a report looks good. Because the accounting should lead somewhere: to responsibility, to action, and ultimately to repair.

## The idea behind the system

CarbonX treats carbon responsibility as an annual cycle.

A company begins with an emissions allowance. Its reported and measured activity is accounted for throughout the year.

- **Stay below the allowance:** the unused balance becomes a surplus that can carry forward. It does not simply disappear at year-end; it waits for the next year.
- **Exceed the allowance:** the shortfall becomes a carbon-credit obligation.
- **Settle the obligation:** acquire the required credits through the marketplace and surrender them against the deficit.

A carbon credit represents one tonne of carbon dioxide equivalent reduced, avoided, or removed under the applicable crediting methodology. In CarbonX, credits are not merely numbers to hold in an account. Their surrender is the act that settles an obligation.

There is another rule I care deeply about: **unverified figures still count against you.** Missing evidence must not become a convenient escape route from accountability. The system distinguishes reported, metered, and simulated data, but uncertainty is visible — never quietly mistaken for proof.

The goal is not to make non-compliance harder to notice. The goal is to make responsibility harder to avoid.

## What lives inside CarbonX

### 1. Carbon accounting & annual compliance

The heart of the platform.

CarbonX tracks a company's emissions against its annual allowance, calculates surplus or deficit, determines the credits owed, and makes the applicable deadline visible. It follows the obligation through to settlement rather than stopping at a dashboard total.

When a company is short, CarbonX can search fixed-price listings and live auctions to identify a cost-effective route to cover the deficit.

### 2. Carbon Credit Marketplace

A marketplace built around the credits that companies need to settle their obligations.

- Fixed-price credit listings
- Live auctions
- Whole-tonne credits with serial numbers
- Two-person approval for credit issuance

The intention is to make credit movement traceable and accountable, not an opaque exchange of convenient numbers.

### 3. Carbon Risk & Alerts

Nobody should discover in December that they crossed their annual emissions limit months ago.

Carbon Risk & Alerts watches the year as it unfolds, identifies the direction in which emissions are moving, and warns when the current trajectory points towards a compliance deficit.

The point of an alert is not to announce a failure after it happens. It is to give a company time to change what happens next.

### 4. Carbon Intelligence Agent

A company should not need to understand every table, calculation, and compliance rule to understand its position.

The Carbon Intelligence Agent reads the company's own platform data and translates it into plain-language answers and practical guidance. It is designed to make the information actionable, not merely conversational.

### 5. Neural Forecasting Lab

Forecasting should earn the right to be shown.

The Neural Forecasting Lab includes neural networks implemented from scratch in NumPy, alongside gradient-boosting models, for forecasting emissions and carbon-credit prices.

One design decision matters to me more than a flashy prediction: **a model should not be displayed just because it produced a number.** Forecasts are evaluated against a naive baseline using walk-forward testing. If a model does not beat that baseline, CarbonX says so instead of presenting a weak forecast as intelligence.

A system that can admit when it does not know is more useful than one that is always confident.

### 6. Digital Twin

A virtual representation of a plant that makes it possible to explore *what if?* scenarios before making changes in the real world.

The idea is simple: understand the possible carbon impact of a decision before committing to it.

### 7. Audit reports & evidence

Every important number should be able to explain where it came from.

CarbonX's audit reports expose the calculation behind emissions figures: quantity, emission factor, methodology, and data origin. The platform distinguishes reported, metered, and simulated values.

Evidence files are fingerprinted using SHA-256 and checked again when accessed. The person who submits evidence cannot approve that same evidence.

I want an audit trail that does not ask people to trust a number simply because it appears in a well-designed interface.

### 8. Consequences & settlement

A promise without a consequence can become decoration.

When a company closes a year with an unsettled deficit, the platform records the missing-credit obligation and the applicable fee. Selling is restricted until the obligation is settled, while buying remains possible — because the purpose is to make compliance achievable, not to block the path back to it.

**The goal was never punishment. The goal is repair.**

### 9. Traceability & blockchain anchoring

Credit events are linked to the events before them, creating a chain whose integrity can be checked. Altering an earlier event causes the chain to fail validation.

The platform also includes a pathway for anchoring commitments to a blockchain. The current implementation has been tested against an in-memory chain, not a live public network.

The `/methodology` page is part of this philosophy: CarbonX should be clear about what it does, what it assumes, and what it is not.

---

## A principle I try to follow while building

I love ambitious technology. I love the mathematics behind a model, the elegance of a system that fits together, and the feeling of making something difficult finally work.

But technical complexity is not the destination.

**A beautiful system that nobody can use is unfinished.** Every model, feature, calculation, and interface should have a reason to exist. It should help someone understand a problem, make a better decision, or take a meaningful action.

That is the standard I want CarbonX to move towards: not technology for the sake of technology, but engineering with a purpose.

I am building this in public, learning through the difficult parts, questioning my own assumptions, and trying to make every layer — from the accounting logic to the smallest interface detail — deserve its place.

I would rather build something honest and useful than something impressive only in a screenshot.

## Run CarbonX locally

### Requirements

- Python 3.9 or newer
- `pip`

### Installation

```bash
git clone https://github.com/nidhishsheka/CarbonX.git
cd CarbonX

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Create a simulated environment

The following command creates a demo database with 40 plants and 240 days of simulated emissions:

```bash
python3 data/simulate_all.py --out cc_full.db --plants 40 --days 240 \
    --force --admin-password "admin-pass-12345"
```

### Start the application

```bash
CARBONX_DB=cc_full.db python3 wsgi.py
```

Open [http://localhost:5000](http://localhost:5000) and sign in with:

- **Username:** `admin`
- **Password:** the password supplied to `--admin-password`

The password shown above is for a local demonstration only. Use your own password for any other environment.

**macOS note:** If the application cannot bind to port `5000`, AirPlay Receiver may already be using it. Check System Settings and change the port or disable the conflicting service.

### Run the tests

```bash
python3 -m pytest -q
```

The project has approximately 1,900 tests running against SQLite. PostgreSQL is also supported by the same codebase and checked with the same test suite.

---

## The honest limits

I want the boundaries of this project to be as visible as its ambitions.

CarbonX is a working prototype and an exploration of how carbon accounting, compliance, credit markets, and intelligence tools could fit together. It is **not** a certified carbon registry, and it is **not** ready to be treated as an authoritative compliance system.

A few things worth knowing before using it:

- **The data is simulated.** Real-world use requires verified emissions data, appropriate emission factors, and a dependable data-intake process.
- **The methodology is not certified.** CarbonX is not accredited as a registry or verification standard. See `/methodology`.
- **Blockchain anchoring is not connected to a live network.** The current implementation has been tested against an in-memory chain.
- **Penalty fees are recorded, not collected.** There is no payment collection system behind them.
- **Evidence is stored locally.** A production deployment needs persistent storage, backups, and an appropriate evidence-retention strategy.
- **Deployment has not been fully verified.** The Docker image has not been built, and the Render deployment path is unverified.
- **No independent security review or load test has been completed.**

These are not footnotes I want to hide. They are part of the project. If CarbonX is going to stand for accountability, its own claims must be accountable too.

## Technology

- **Backend:** Python, Flask
- **Database:** SQLite and PostgreSQL
- **Machine learning:** scikit-learn, gradient boosting
- **Neural networks:** NumPy implementations written from scratch
- **Integrity:** SHA-256 evidence fingerprinting and chained credit-event records

## What comes next

CarbonX is a continuing project. The larger ambition is to keep strengthening the relationship between emissions data, transparent accounting, credible forecasting, market mechanisms, and verifiable action.

There is a lot left to question, test, improve, and build. That is part of the work.

If you explore the project, find a flaw, have a thoughtful suggestion, or want to contribute, I would genuinely welcome it. Especially the difficult questions — the ones that make the system better.

---

## A final note

I started CarbonX with a simple discomfort: we have become very good at measuring the damage, but measurement alone does not repair anything.

I want to build systems that connect knowledge to responsibility and responsibility to action.

**I built CarbonX because I believe a promise to the sky should be one you can check.**

— **Nidhish Sheka**

[Personal website](https://nidhishsheka.cv) · [GitHub](https://github.com/nidhishsheka)

`#6174_hn.sheka`
