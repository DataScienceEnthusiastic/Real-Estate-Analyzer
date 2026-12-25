# Real Estate Analyzer — Pune Residential Underwriter

[![CI](https://github.com/DataScienceEnthusiastic/Real-Estate-Analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/DataScienceEnthusiastic/Real-Estate-Analyzer/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

**An institutional-style quantitative underwriting dashboard for Pune residential real estate — built to answer one question with auditable numbers: should you buy this home, at this price, on your income — and what would have to go wrong for that answer to change?**

Most property calculators stop at EMI. This engine underwrites the full decision: statutory acquisition costs, tax treatment, downside survival under rate/vacancy/exit shocks, yield sanity, and wealth creation versus simply investing the same money elsewhere. Every assumption carries a source and a confidence level; every output can be traced back to its formula.

> **Decision support only** — not legal, tax, financial, or investment advice. See [Model Risk & Limitations](docs/model_risk.md).

---

## What it decides

For a given property, buyer profile, and financing structure, the engine emits a **GO / CAUTION / NO-GO** verdict from four hierarchical gates:

| Gate | Question it answers | Key checks |
| :--- | :--- | :--- |
| **1. Affordability & Liquidity Safety** | Can you carry this without endangering yourself? | FOIR, emergency-buffer preservation |
| **2. Downside Survival** | Does the deal survive bad luck? | +200 bps rate shock, 6-month vacancy, Year-3 forced exit |
| **3. Yield & Valuation Sanity** | Is the price defensible? | DSCR, Market-to-Ready-Reckoner ratio |
| **4. Wealth Creation** | Does it beat the alternatives? | Post-tax SBI FD and cash-flow-parity Nifty 50 TRI benchmarks |

Gate thresholds live in `data/assumptions/underwriting_profiles.yaml` (`moderate` profile) — they are configuration, not hidden constants.

## Smart Micro-Market Finder (`All Zones`)

Instead of underwriting one property at a time, `All Zones` mode automatically underwrites **all 43 Pune localities** in the dataset against your financial profile and returns the **Top 3 ranked areas** with alignment scores and rationale — so "where in Pune?" gets the same quantitative treatment as "should I buy?".

## Statutory & tax engine

Maharashtra/India rules are modelled explicitly, not approximated:

- **Acquisition:** urban/rural stamp-duty slabs on `max(agreement value, carpet area × Ready Reckoner rate)`, female-ownership rebates, registration-fee cap, GST 1%/5% on under-construction homes with affordable-housing thresholds, Section 194-IA TDS flagging, MOTD/loan origination fees
- **Financing:** RBI LTV tier caps, EMI amortisation, month-by-month Pre-EMI interest on cumulatively disbursed construction tranches
- **Operations & tax:** rent escalation, vacancy, CapEx reserve → NOI; Section 24(a)/(b) including 5-year pre-construction interest amortisation; Section 71B 8-year loss carry-forward; surcharge tiers — labelled transparently as **Estimated tax impact**
- **Exit & returns:** post-July 2024 LTCG rules (12.5% + surcharge/cess), exit discount and brokerage, **annual IRR** and **dated XIRR** solved separately from a reconciled cash-flow ledger

Full methodology: [docs/financial_engine_methodology.md](docs/financial_engine_methodology.md)

## Glass-box proofs & exports

No black-box scores. The UI shows step-by-step live formula proofs across every tab, and exports a multi-page **PDF memorandum** (embedded charts + All-Zones Top 3 report) and a full **CSV audit export** so any number can be checked outside the app.

## Data provenance — confidence is a first-class field

Every statutory rule, tax parameter, market proxy, and scenario shock is loaded from `data/assumptions/*.yaml` through an `AssumptionRegistry`; a missing key raises an error instead of silently falling back to a hidden constant. Each assumption records its source and a confidence level:

- **`high`** — statutory/regulatory rule verified against a primary source (e.g. IGR Maharashtra stamp duty, CBIC GST, RBI LTV circular)
- **`medium`** — published institution rate or historical benchmark (e.g. SBI card/FD rates, Nifty 50 TRI trailing CAGR)
- **`low`** — placeholder or proxy, always surfaced in the UI **Warnings & Data Confidence** panel and in exported reports

Locality data (`data/pune_locality_master_v3.csv`, 43 localities) carries per-field source URLs and source counts for Ready Reckoner rates and appreciation; unit-level market data, macro constants, and zone-risk tables follow the same pattern. Details: [docs/assumptions.md](docs/assumptions.md)

## Architecture (Two-Pillar Design)

Calculation, validation, assumptions, data confidence, and audit tracing are separated from the Streamlit UI, and statistical calibration lives cleanly in its own read-only pillar:

- **Pillar 1 — Deterministic Underwriting Engine (`src/engine/`):** Multi-asset statutory costs, LTV/EMI/Pre-EMI, tax estimates, cash-flow ledger, IRR/XIRR, decision gates, and vectorized batch simulator (`run_monte_carlo_batch`).
- **Pillar 2 — Statistical & Calibration Layer (`src/stats/`):** Read-only ingestion of `pune-final-datasets/`, distribution diagnostics, Empirical Bayes shrinkage priors, DerSimonian-Laird variance decomposition, and macro effective-sample-size audits.
- **Outputs-as-Evidence Policy:** Artifacts written to `outputs/pillar2/phase1/` and `outputs/pillar2/phase1_5/` (CSVs, JSON priors, Markdown summaries, diagnostic PNGs) serve as reproducible audit evidence pinned by SHA-256 input fingerprints, RNG seeds, and library versions — they are **never** silently joined into cross-validation folds or treated as causal forecasts.

```text
app.py                     # Streamlit dashboard (UI only)
src/
├── engine/                # Pillar 1: pure deterministic calculation core
│   ├── acquisition.py     #   stamp duty, RR floor, GST, TDS, fees
│   ├── debt.py            #   RBI / commercial / plot LTV caps, EMI
│   ├── pre_emi.py         #   construction-tranche Pre-EMI interest
│   ├── operations.py      #   rent, vacancy, NOI, land/structure split
│   ├── tax.py             #   Section 24/71B, estimated tax impact
│   ├── exit.py            #   sale proceeds, capital-gains tax
│   ├── cashflow_ledger.py #   dated monthly ledger (reconciles to annual)
│   ├── returns.py         #   IRR / XIRR solvers
│   ├── benchmarks.py      #   SBI FD & Nifty 50 TRI parity benchmarks
│   ├── batch_runner.py    #   NumPy-vectorized multi-path simulator
│   └── underwriting.py    #   scenario matrix + gate orchestration
├── stats/                 # Pillar 2: statistical priors & hardening
│   ├── data_loader_v2.py  #   read-only loaders for pune-final-datasets/
│   ├── phase1_dgp_priors.py           # Phase 1 DGP, Bayes, macro audits
│   └── phase1_5_calibration_priors.py # Phase 1.5 DL EB, yield, dispersion
├── decision_gates.py      # 4-gate GO / CAUTION / NO-GO engine
├── recommender.py         # All-Zones micro-market finder (Top 3 of 43)
├── assumptions/           # AssumptionRegistry over data/assumptions/*.yaml
├── data_quality/          # data-confidence scoring
├── validation/            # input validation
├── audit/                 # trace + report generation
├── explainer.py           # glass-box formula proofs
├── export_engine.py       # CSV / Excel audit export
└── pdf_generator.py       # PDF memorandum export
data/
├── assumptions/           # statutory, tax, market, scenario, profile, stochastic YAMLs
├── pune_locality_master_v3.csv   # 43 localities, sourced RR/appreciation
├── pune_unit_market_data_v3.csv  # unit-level price/rent medians
├── pune_macro_constants_v2.csv   # sourced macro parameters
└── pune_zone_risk_v2.csv         # liquidity / delay / vacancy by zone
pune-final-datasets/       # read-only cleaned multi-asset & macro datasets
scripts/                   # CLI runners for Pillar 2 Phases 1 and 1.5
outputs/pillar2/           # reproducible audit evidence (CSVs, JSON, MD, PNGs)
tests/                     # unit + baseline + stats invariant tests
docs/                      # assumptions, methodology, model risk
```

## Quick start

Requires **Python 3.11+**.

**Linux / macOS (bash):**
```bash
git clone https://github.com/DataScienceEnthusiastic/Real-Estate-Analyzer.git
cd Real-Estate-Analyzer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/DataScienceEnthusiastic/Real-Estate-Analyzer.git
cd Real-Estate-Analyzer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (default `http://localhost:8501`).

## Tests

```bash
pytest tests/ -q
```

Unit tests cover acquisition, debt, Pre-EMI, operations, tax, returns, decision gates, assumptions, data quality, and validation, plus a baseline test pinning current engine behaviour. The same suite runs in CI on every push and pull request to `main` (Python 3.11 and 3.12) — see [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Documentation

| Document | What it covers |
| :--- | :--- |
| [docs/assumptions.md](docs/assumptions.md) | Every assumption file, its sources, and how confidence levels work |
| [docs/financial_engine_methodology.md](docs/financial_engine_methodology.md) | Acquisition, debt/Pre-EMI, operations/tax, exit/IRR/XIRR, gates |
| [docs/model_risk.md](docs/model_risk.md) | Limitations, proxy assumptions, and what not to use this for |

## Limitations

Summarised from [docs/model_risk.md](docs/model_risk.md) — read it before trusting any output:

- **Decision support only**, not advice; consult a CA, advocate, and SEBI-registered advisor before committing capital
- Tax outputs are **estimated tax impact**, not exact tax payable — individual positions vary (perquisites, joint-owner splits, Section 54/54EC, grandfathering, Finance Act changes)
- Maintenance and property-tax figures are low-confidence proxies unless exact society/municipal bills are entered
- The under-construction disbursement schedule is a placeholder without a project-specific bank/builder schedule
- Scenario shocks and appreciation are forward-looking assumptions, not statistically calibrated forecasts
- Locality market inputs are portal/IGR aggregates (**Market Data Confidence: Low**), not verified comparable closing deeds

## Author

**Uday Vijay Diware** — [GitHub](https://github.com/DataScienceEnthusiastic) · [LinkedIn](https://www.linkedin.com/in/uday-diware) · udaydiware@gmail.com

## License

MIT — see [LICENSE](LICENSE).
