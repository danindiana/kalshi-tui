# Comparative Postmortem Report for Kalshi Trading System

## 1. Code Iterations & Locations

- **2026-04-13_070918_kalshi-session**
  - **Location:** `./archive/2026-04-13_070918_kalshi-session`
  
- **2026-04-13_141530_kalshi-trend-gate**
  - **Location:** `./archive/2026-04-13_141530_kalshi-trend-gate`
  
- **2026-04-15_070918_kalshi-improvements-phaseA**
  - **Location:** `./archive/2026-04-15_070918_kalshi-improvements-phaseA`
  
- **2026-04-15_194344_1776300224_kalshi-improvements-phaseA-B**
  - **Location:** `./archive/2026-04-15_194344_1776300224_kalshi-improvements-phaseA-B`
  
- **2026-04-15_210830_kalshi-classifier-enhancements**
  - **Location:** `./archive/2026-04-15_210830_kalshi-classifier-enhancements`
  
- **2026-04-16_071202_kalshi-session**
  - **Location:** `./archive/2026-04-16_071202_kalshi-session`
  
- **2026-04-16_144816_kalshi-trend-gate**
  - **Location:** `./archive/2026-04-16_144816_kalshi-trend-gate`

## 2. What Went Right

### Successful Implementations and Architectural Decisions:

- **Streak Breaker Feature**: Implemented and successfully engaged in production, effectively managing consecutive losses by triggering a cooldown period.
  
- **Conviction Gate**: Introduced inside the `find_opportunities` function to filter out strikes with low conviction, improving trade selection.

- **Regime Detector**: Added logic that adjusts Kelly stake based on RSI values to manage risk during extreme market conditions.

- **Net Stake Reconciliation**: Implemented to ensure robust portfolio management by netting opposing positions based on conviction levels.

- **Automated Trading Timer**: Set up the `kalshi-auto-trader.timer` to automatically trigger trades at specified intervals, enhancing operational efficiency.

- **Trade Logging and Reporting**: Detailed trade logs and reports provide valuable insights into trading performance.

## 3. What Went Wrong

### Bugs, Architectural Failures, or Logical Flaws:

- **Classifier Over-sprawl**: The previous classifier logic was placing excessive trades per run, leading to potential issues with sprawl and variance management.

- **Conviction Gate Behavior**: The initial implementation of the conviction gate skipped strikes with low conviction during live testing, requiring adjustments for optimal performance.

- **Net Stake Reconciliation Issues**: An earlier fix blocked all opposing signals, which was too conservative. The new logic allows strong opposing signals to survive only if their conviction is significantly higher than the threshold.

- **Trend Detection Failure**: The current classifier struggles with sustained directional trends in BTC prices, indicating that its trend prediction capabilities need enhancement.

- **RSI as Trend Sensor**: Identified as an inadequate trend sensor due to its limitations in detecting rapid price movements, necessitating a more sophisticated approach.

## 4. What Needed Fixing

### Issues Requiring Immediate Attention or Addressed in Subsequent Iterations:

- **Classifier Logic Adjustments**: The classifier's failure to predict bullish/bearish trends correctly required enhancements and adjustments.

- **Conviction Gate Optimization**: Initial implementation issues with the conviction gate needed fixing to ensure optimal trade selection.

- **Net Stake Reconciliation Refinement**: Early fix for net stake reconciliation was too conservative, requiring logical refinements to balance risk management.

- **Trend Detection Mechanism**: Implemented a defensive gate to suppress bets during sustained uptrends and explored alternative trend sensors to improve prediction accuracy.

## 5. What Was and Was Not Implemented

### Comparison of Planned/Scaffolded Features vs. Actually Executed Code:

#### Successful Implementations:
- **Conviction Gate**: Successfully implemented inside the `find_opportunities` function.
- **Regime Detector**: Implemented after Kelly stake computation in `auto_trader.py`.
- **Net Stake Reconciliation**: Implemented in the reconciliation block before the top-N cap.
- **Automated Trading Timer**: Set up to automatically trigger trades at specified intervals.
- **Streak Breaker Feature**: Implemented and engaged in production.

#### Scaffolded Features Not Executed:
- **Phase B Scaffolds** (`orderbook_features.py` and `classifier_ensemble.py`): These were mentioned as Phase B scaffolds but not fully implemented or integrated into the system.
  
#### Planned Enhancements:
- **Dynamic Bet Sizing**: While there are hints at implementing dynamic bet sizing strategies based on market conditions, no concrete implementation is described in the provided context.

#### Identified Issues Not Addressed:
- **Defensive Gate Implementation**: Although a defensive gate to suppress bets during sustained uptrends was mentioned, it remains a pending task.
- **RSI Sensor Replacement**: While RSI is identified as an inadequate trend sensor, there are no plans or actions taken to replace or adjust this metric in the provided context.

This comparative postmortem report highlights the successes and challenges encountered across the iterations of the Kalshi trading system. It provides insights into what was effectively implemented, what issues arose, and what still needs attention for further improvements.