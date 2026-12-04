"""Phase 9 - the platform layer: credentials, rate limits, events, notifications, verifiable audit reports.

Design rules
  * Credentials prove WHO is calling; they never grant more than the user behind them. Role and establishment always
    come from the database row, never from a token claim.
  * Rate limits and revocation are decided in the database so they hold across processes and take effect at once.
  * Events are written in the same transaction as the change that caused them (transactional outbox); consumers keep
    their own cursors, retry with back-off and dead-letter, so a slow or broken consumer never blocks a trade.
  * Everything external (HTTP out, Kafka) goes through a small injectable adapter so it can be tested without a network.
"""
