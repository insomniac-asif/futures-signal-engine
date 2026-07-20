"""Prop-eval pass-probability simulator.

Encodes a LucidFlex-style eval (EOD trailing drawdown + daily loss limit + profit
target + consistency rule) and Monte-Carlos a strategy's daily-P&L distribution
through it to get an honest P(pass) + pass-EV after the fee. Reuses the EOD-trailing
DrawdownTracker. The honest test of whether the futures engine has any real edge
under live prop rules — a crisp, falsifiable signal.
"""
