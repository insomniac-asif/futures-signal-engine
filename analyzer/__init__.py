"""YouTube trading-strategy analyzer.

Pipeline: harvest (channel -> transcripts) -> extract (transcript -> StrategySpec
via ABL) -> backtest (StrategySpec -> Signals -> existing engine, net of costs)
-> honest verdict. Built to vet ANY strategy YouTuber, not just one.
"""
