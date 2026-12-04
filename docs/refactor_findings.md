# Refactor Findings (Phase 0 Inspection)

Observed baseline issues and hidden hardcoded assumptions discovered prior to refactoring:

1. **Raw `macro[...]` dictionary lookups across engine modules:**
   `src/finance_engine.py` indexes `macro["stamp_duty_urban_male_pct"]`, `macro["registration_fee_pct"]`, etc. without structured metadata, source confidence tracking, or explicit missing-assumption error reporting.

2. **Hardcoded numeric rules & heuristics in core logic:**
   - **Pre-EMI linear drawdown (`0.55`):** `src/finance_engine.py` models construction pre-EMI as `(loan_amount * 0.55) * monthly_rate` instead of an explicit tranche schedule.
   - **Brokerage GST (`1.18`):** Buy/sell brokerage multiplies portal brokerage by hardcoded `1.18`.
   - **Equity capital-gains & STCG/LTCG defaults in benchmarks (`0.125`, `0.20`, `125_000.0`) and `0.04` Cess (`1.04`) / `200_000.0` Section 24(b) cap:** Embedded directly in `src/finance_engine.py`.
   - **Recommender & UI proxy hardcodes:** `expected_sba_sqft * 4.0` (society maintenance proxy) and `* 0.0025` (municipal property tax proxy) live directly in `app.py` and `src/recommender.py`.
   - **Hardcoded scenario shifts:** `+0.015`, `-0.025`, `+0.020`, `0.065` floor in `run_full_underwriting_matrix` and `src/advanced_analysis.py`.
   - **Hardcoded decision-gate thresholds:** `0.40`, `0.50`, `0.60`, `3.0`, `0.65`, `0.75`, `2.50`, `2.0` live directly inside `src/decision_gates.py`.
   - **Finance calculations inside UI (`app.py`):** Some minor ratio/display math (`_default_ptax_for`, `_sync_benchmarks_to_state` maintenance/property tax estimates, 5%-negotiated discount call) sit in `app.py` rather than dedicated assumption-backed engine functions.

3. **No structured Calculation Trace or Confidence Layer:**
   `src/explainer.py` formats explanations specifically for Streamlit tabs, but engine functions do not return a machine-readable `TraceCollector` alongside numeric results for CSV/Excel/PDF exports.
