"""Standalone-but-composable valuation adjustment modules: cva, dva, fva,
mva, kva. Each is independently importable (e.g.
``from xva_engine.xva.dva import compute_dva``) so a caller only needs to
pull in the adjustments it wants. ``suite`` orchestrates all of them
against one shared Monte Carlo simulation.
"""
