# Trading credits

## Listings, bids and matching
A listing is an ask: a seller offers credits at a price. A bid is a standing buy offer with a maximum price. Matching is price-time priority, and a trade executes at the
resting order's price, so a bid never pays more than its maximum and an ask never sells below its price. Credits in a listing are reserved in the seller's wallet until they are sold or the listing is cancelled.

## Safety of the trading engine
Every state change runs in one database transaction so concurrent buyers cannot oversell. Credits are conserved: trading only moves credits between wallets. Cash balances are not modelled, so bids do not escrow money.

## Reference price
The advisory reference price is the volume weighted average of the last 20 trades, adjusted by market pressure (credits needed versus credits listed, at most plus or minus 10 percent) and by the price forecast
(at most plus or minus 5 percent, only if the forecast beat its naive baseline). It never forces a trade.

## Dutch auctions
A Dutch auction starts at a high price and falls on a clock to the seller's reserve price. The first buyer to accept at the current price wins, and partial fills are allowed. Credits are reserved from the seller while the auction runs, and unsold credits are released when it expires or is cancelled.
Under standard assumptions every common auction format earns the seller the same expected revenue (revenue equivalence), but real bidders who do not shade their bids overpay in a Dutch clock.

## The tamper-evident ledger
Each trade is appended to a hash chain in the same transaction as the trade. The verify check re-derives every hash and compares each block with the live transaction, so edits, deletions and reordering are detected.
Someone with full database write access could rebuild the chain, so the head hash should be saved elsewhere.
