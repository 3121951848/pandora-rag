"""
Stage 3: integrated evaluation of E-process / E-value risk monitoring with probe stopping policies.

Design notes:
  - Stage 2 checkpoint loading, feature concatenation, and inference details live in ``stage3.adapters.stage2_probe``
  - ``evalue.py``：E-wealth tracker and betting multipliers (indicator / outcome-aware)
  - ``quality_model.py``：P(F1>=gamma) quality predictor (LogReg + calibration diagnostics)
  - ``stopping.py``：Stopping-policy simulation (Probe / E-value gating / CP gating / distribution-shift construction)
  - ``config.py``：Stage3Config (betting strategy, distribution shift, multiple gamma/alpha values)
  - ``run_stage3.py``：Main entry point (CLI to JSON, cumulative-error curves, wealth traces, and Markdown reports)
"""
