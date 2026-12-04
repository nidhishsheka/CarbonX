# CarbonX

**Every company leaves a mark on the sky. CarbonX makes sure it answers for it.**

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

---

## Why I built this

Every chimney, every truck, every unit of electricity leaves something behind.
We call it a **carbon footprint**. And for too long, a company could measure
that mark, write it in a report, and look away.

I didn't want to build another dashboard that lets people look away.

CarbonX is built on one promise, and I mean it with every line of code:

> **Every company must end every year carbon neutral.**

Each company gets a yearly allowance. Stay under it, and the surplus is yours;
it never expires, it waits for next year like a seed. Go over it, and you owe
the sky **carbon credits**. A carbon credit is proof that one tonne of carbon
dioxide was kept out of the air, or pulled back out of it. You buy them on the
marketplace, you surrender them, the debt is cleared. Nothing else counts.

---

## What lives inside

**Carbon neutrality, year by year.** The platform tells a company exactly what
it owes and by when. Unverified figures still count against you, because you
cannot escape your emissions by failing to prove them. And it never leaves a
company alone with its debt: it searches every fixed-price listing and every
live auction and finds the cheapest road back to neutral.

**Carbon Credit Marketplace.** Fixed-price listings and live auctions. Credits
are whole tonnes with serial numbers, and every issuance needs two people.

**Carbon Risk & Alerts.** Nobody should be surprised in December. It watches
the year as it unfolds and warns early: at this pace, you will cross your line.

**Carbon Intelligence Agent.** Ask it what to do. It reads the company's own
numbers and answers in plain words.

**Neural Forecasting Lab.** Neural networks written from scratch in NumPy, plus
gradient boosting, forecasting emissions and credit prices. Here is the part I
am proudest of: a forecast is shown only if it beat a naive baseline in
walk-forward testing. If it did not, the page says so and shows nothing. A
machine brave enough to admit when it does not know.

**Digital Twin.** A virtual copy of a plant, so a company can ask "what if?"
before it changes anything in the real world.

**Audit reports.** Year by year, figure by figure. Every number shows its
working: the quantity, the emission factor, the methodology, and whether the
data was reported, metered, or simulated. Evidence files are fingerprinted with
SHA-256 and re-checked every time they are opened. The person who attaches
evidence can never be the one who approves it.

**Consequences.** A promise without a price is only a wish. A company that
closes a year short owes the missing credits plus a fee, and cannot sell until
both are settled. It can still buy, because the goal was never punishment.
The goal is repair.

**Trust you can check.** Every credit event is chained to the one before it.
Rewrite the past and the chain visibly breaks. Commitments can be anchored to a
blockchain. And the `/methodology` page says plainly what this platform is not.

---

## Run it

You need Python 3.9 or newer.

```bash
git clone https://github.com/nidhishsheka/CarbonX.git
cd CarbonX
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# build a simulated world: 40 plants, 240 days of emissions
python3 data/simulate_all.py --out cc_full.db --plants 40 --days 240 \
    --force --admin-password "admin-pass-12345"

CARBONX_DB=cc_full.db python3 wsgi.py
```

Open http://localhost:5000 and sign in as `admin` with the password above.
That password is for your local demo only. Choose your own for anything else.

On a Mac, if the page will not load, AirPlay Receiver may be holding port 5000.
Turn it off in System Settings.

Run the tests:

```bash
python3 -m pytest -q
```

About 1,900 tests run on SQLite. PostgreSQL is supported through the same code
and checked with the same suite.

---

## The truth about its limits

I would rather tell you than have you find out.

- **It is a prototype, not a certified registry.** CarbonX is not accredited and
  its methodology is not certified. The `/methodology` page says so.
- **The data is simulated.** Real use would need real emission factors and a
  real data intake process.
- **Blockchain anchoring is tested only against an in-memory chain,** never a
  live network.
- **Penalty fees are recorded, not collected.** There is no payment system
  behind them.
- **Evidence files are stored on local disk.** On a host that wipes its disk
  on redeploy, you would need persistent storage and backups.
- **The Docker image was never built,** and Render deployment is unverified.
- **No security review or load test has been done.**

---

## Built with

Flask, SQLite or PostgreSQL, scikit-learn, gradient boosting, and neural
networks written from scratch in NumPy.

---

*Built by Nidhish Sheka, B.Tech Information Science and Engineering,
NMAM Institute of Technology, Nitte.*

*I built this because I believe a promise to the sky should be one you can
check.*

`#6174_hn.sheka`
