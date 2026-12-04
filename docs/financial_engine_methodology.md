# Financial Engine Methodology (`src/engine/`)

The underwriting engine separates calculation, validation, assumptions, data confidence, and audit tracing out of the Streamlit UI (`app.py`):

1. **Acquisition Cost Methodology (`src/engine/acquisition.py`):**
   - Statutory stamp duty base is `max(agreement_value, carpet_area_sqft * rr_rate_primary_sqft)`.
   - Jurisdiction base rate (urban vs. rural) less buyer ownership rebate (`sole_female`, `female_joint`, `male_female_50_50`) determines stamp duty.
   - Registration fee applies `registration_fee_pct` capped at `registration_fee_cap_inr`.
   - Under-construction GST checks statutory affordable thresholds (`gst_uc_affordable_price_cap_inr` and `gst_uc_affordable_carpet_cap_sqft`).
   - Section 194-IA TDS (1% at/above threshold) is flagged for compliance and excluded from buyer all-in cost.

2. **Loan, EMI & Pre-EMI Methodology (`src/engine/debt.py`, `src/engine/pre_emi.py`):**
   - RBI LTV ceiling follows tiered circular caps against `agreement_value_inr`.
   - Fixed EMI uses standard monthly annuity compounding (or straight-line principal divisor at 0% interest).
   - Under-construction Pre-EMI calculates month-by-month simple interest strictly on cumulatively disbursed tranches (`calculate_pre_emi_interest`), validating tranche percentages sum to `1.0`.

3. **Operating Cash Flow & Tax Estimate Methodology (`src/engine/operations.py`, `src/engine/tax.py`):**
   - Escalates gross rent (`annual_rent_escalation_pct`) and operating costs (`cpi_inflation_pct`), deducts scenario vacancy (`vacancy_months / 12`) and CapEx reserve, yielding Net Operating Income (`NOI`).
   - Estimated House Property tax applies `rental_std_deduction_pct`, Section 24(b) interest (+ 5-year post-possession amortization of pre-construction interest), and New vs. Old regime loss set-off/carryforward (`hp_loss_carryforward_years`) labeled transparently as **Estimated tax impact**.

4. **Exit, IRR & Dated XIRR Methodology (`src/engine/exit.py`, `src/engine/cashflow_ledger.py`, `src/engine/returns.py`):**
   - Exit proceeds equal appreciated sale value (`(1 - exit_discount)`) minus exit brokerage, loan balance at holding year `H`, and estimated short-term vs. long-term capital gains tax (`calculate_capital_gains_tax`).
   - Discrete **Annual IRR** solves `NPV(r) = 0` over annual equity cash flows (`brentq`).
   - **Dated XIRR** builds a dated monthly operating + debt + year-end tax + exit `CashFlowLedger` (whose sum reconciles to the annual vector without double-counting loan disbursement) and solves `XNPV(r) = 0` on actual day counts (`days / 365.0`). Both IRR and XIRR are surfaced separately.

5. **Scenarios, Benchmarks & Decision Gates (`src/engine/underwriting.py`, `src/engine/benchmarks.py`, `src/decision_gates.py`):**
   - Scenario matrix pulls shifts from `data/assumptions/scenario_sets.yaml`.
   - SBI FD (post-tax) and Nifty 50 TRI benchmarks compound identical upfront equity + annual deficit parity contributions.
   - Four hierarchical gates (Affordability, Downside Survival, Yield/Valuation, Wealth Creation) evaluate against `data/assumptions/underwriting_profiles.yaml` (`moderate`) to emit `GO`, `CAUTION`, or `NO-GO`.
