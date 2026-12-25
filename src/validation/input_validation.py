from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.models import FinancingInput, InvestorProfile, PropertyInput


@dataclass(frozen=True)
class ValidationIssue:
    """Represents a blocking input error or non-blocking financial sanity warning."""

    field: str
    severity: str  # "error" or "warning"
    message: str


def _estimate_monthly_emi_for_validation(principal: float, annual_rate: float, tenure_years: int) -> float:
    if principal <= 0.0 or tenure_years <= 0:
        return 0.0
    if annual_rate <= 0.0:
        return principal / float(tenure_years * 12)
    r = annual_rate / 12.0
    n = tenure_years * 12
    factor = (1.0 + r) ** n
    return principal * (r * factor) / (factor - 1.0)


def validate_investor_profile(profile: InvestorProfile) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    if profile.net_monthly_income_inr < 0:
        issues.append(ValidationIssue("net_monthly_income_inr", "error", "Net monthly income cannot be negative."))
    if profile.existing_monthly_emis_inr < 0:
        issues.append(ValidationIssue("existing_monthly_emis_inr", "error", "Existing monthly EMIs cannot be negative."))
    if profile.monthly_living_expenses_inr < 0:
        issues.append(ValidationIssue("monthly_living_expenses_inr", "error", "Monthly living expenses cannot be negative."))
    if profile.total_liquid_savings_inr < 0:
        issues.append(ValidationIssue("total_liquid_savings_inr", "error", "Total liquid savings cannot be negative."))
    if profile.marginal_tax_slab_pct < 0 or profile.marginal_tax_slab_pct > 0.50:
        issues.append(ValidationIssue("marginal_tax_slab_pct", "error", "Marginal tax slab must be between 0% and 50%."))
    if profile.surcharge_rate_pct < 0 or profile.surcharge_rate_pct > 0.50:
        issues.append(ValidationIssue("surcharge_rate_pct", "error", "Tax surcharge rate must be between 0% and 50%."))

    return issues


_VALID_ASSET_CLASSES = {"residential_flat", "commercial_shop", "na_plot", "independent_house"}


def validate_property_input(property_input: PropertyInput) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    asset_class = getattr(property_input, "asset_class", "residential_flat")
    if asset_class not in _VALID_ASSET_CLASSES:
        issues.append(
            ValidationIssue(
                "asset_class",
                "error",
                f"Invalid asset_class '{asset_class}'. Must be one of: {', '.join(sorted(_VALID_ASSET_CLASSES))}.",
            )
        )

    land_share = float(getattr(property_input, "land_value_share_pct", 0.0))
    if land_share < 0.0 or land_share > 1.0:
        issues.append(
            ValidationIssue(
                "land_value_share_pct",
                "error",
                "Land value share must be between 0.0 and 1.0 (0% to 100%).",
            )
        )

    struct_depr = float(getattr(property_input, "structure_depreciation_pct", 0.0))
    if struct_depr < 0.0 or struct_depr > 0.20:
        issues.append(
            ValidationIssue(
                "structure_depreciation_pct",
                "error",
                "Structure depreciation rate must be between 0.0 and 0.20 (0% to 20%/yr).",
            )
        )

    if property_input.agreement_value_inr <= 0:
        issues.append(ValidationIssue("agreement_value_inr", "error", "Agreement value must be greater than zero."))
    if property_input.carpet_area_sqft <= 0:
        issues.append(ValidationIssue("carpet_area_sqft", "error", "Carpet area (sq.ft) must be greater than zero."))
    if asset_class == "na_plot":
        if property_input.expected_sba_sqft < 0:
            issues.append(ValidationIssue("expected_sba_sqft", "error", "Super built-up area (sq.ft) cannot be negative."))
    elif property_input.expected_sba_sqft <= 0:
        issues.append(ValidationIssue("expected_sba_sqft", "error", "Super built-up area (sq.ft) must be greater than zero."))
    if property_input.monthly_rent_inr < 0:
        issues.append(ValidationIssue("monthly_rent_inr", "error", "Monthly rent cannot be negative."))
    if property_input.rr_rate_primary_sqft < 0:
        issues.append(ValidationIssue("rr_rate_primary_sqft", "error", "Ready Reckoner rate cannot be negative."))

    # Non-blocking sanity warnings
    if property_input.agreement_value_inr > 0 and property_input.monthly_rent_inr >= 0:
        gross_yield = (property_input.monthly_rent_inr * 12.0) / property_input.agreement_value_inr
        max_yield_cap = 0.12 if asset_class == "commercial_shop" else 0.08
        if gross_yield < 0.015 and not (asset_class == "na_plot" and property_input.monthly_rent_inr == 0):
            issues.append(
                ValidationIssue(
                    "monthly_rent_inr",
                    "warning",
                    f"Weak rental yield: Implied gross yield ({gross_yield * 100:.2f}%) is below 1.5%.",
                )
            )
        elif gross_yield > max_yield_cap:
            issues.append(
                ValidationIssue(
                    "monthly_rent_inr",
                    "warning",
                    f"Rent assumption may be unrealistic: Gross yield ({gross_yield * 100:.2f}%) exceeds {max_yield_cap * 100:.1f}%.",
                )
            )

    if property_input.appreciation_rate > 0.12:
        issues.append(
            ValidationIssue(
                "appreciation_rate",
                "warning",
                f"High appreciation assumption: {property_input.appreciation_rate * 100:.1f}%/yr exceeds 12% long-term.",
            )
        )

    rr_value = property_input.carpet_area_sqft * property_input.rr_rate_primary_sqft
    if rr_value > 0 and property_input.agreement_value_inr > 3.0 * rr_value:
        issues.append(
            ValidationIssue(
                "agreement_value_inr",
                "warning",
                f"High premium to RR value: Agreement price is {property_input.agreement_value_inr / rr_value:.1f}x Ready Reckoner value (> 3x).",
            )
        )

    if property_input.property_status == "under_construction" and property_input.avg_uc_delay_months <= 0:
        issues.append(
            ValidationIssue(
                "avg_uc_delay_months",
                "warning",
                "Delay risk may be understated: Under-construction property assumes 0 months construction delay.",
            )
        )

    return issues


def validate_financing_input(financing_input: FinancingInput) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    if financing_input.home_loan_interest_rate_pct < 0 or financing_input.home_loan_interest_rate_pct > 0.25:
        issues.append(
            ValidationIssue(
                "home_loan_interest_rate_pct",
                "error",
                "Home loan interest rate must be between 0% and 25% (0.00 to 0.25).",
            )
        )
    if financing_input.loan_tenure_years <= 0:
        issues.append(ValidationIssue("loan_tenure_years", "error", "Loan tenure must be greater than 0 years."))
    if financing_input.holding_period_years <= 0:
        issues.append(ValidationIssue("holding_period_years", "error", "Holding period must be greater than 0 years."))
    if financing_input.desired_ltv_pct < 0 or financing_input.desired_ltv_pct > 1.0:
        issues.append(
            ValidationIssue(
                "desired_ltv_pct",
                "error",
                "Desired LTV must be between 0% and 100% (0.0 to 1.0).",
            )
        )

    if 0 < financing_input.holding_period_years < 3:
        issues.append(
            ValidationIssue(
                "holding_period_years",
                "warning",
                "Friction costs may dominate: Holding period below 3 years rarely recovers stamp duty and exit fees.",
            )
        )

    return issues


def validate_all(
    profile: InvestorProfile,
    property_input: PropertyInput,
    financing_input: FinancingInput,
    required_upfront_cash: Optional[float] = None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    issues.extend(validate_investor_profile(profile))
    issues.extend(validate_property_input(property_input))
    issues.extend(validate_financing_input(financing_input))

    # Cross-object warnings (skip if core numeric inputs are invalid)
    if (
        property_input.agreement_value_inr > 0
        and financing_input.loan_tenure_years > 0
        and 0.0 <= financing_input.desired_ltv_pct <= 1.0
        and 0.0 <= financing_input.home_loan_interest_rate_pct <= 0.25
    ):
        loan_est = property_input.agreement_value_inr * financing_input.desired_ltv_pct
        emi_est = _estimate_monthly_emi_for_validation(
            loan_est,
            financing_input.home_loan_interest_rate_pct,
            financing_input.loan_tenure_years,
        )
        if profile.net_monthly_income_inr > 0:
            foir_est = (profile.existing_monthly_emis_inr + emi_est) / profile.net_monthly_income_inr
            if foir_est > 0.50:
                issues.append(
                    ValidationIssue(
                        "desired_ltv_pct",
                        "warning",
                        f"Borrowing stress risk: Estimated FOIR ({foir_est * 100:.1f}%) exceeds 50% of net monthly income.",
                    )
                )

        upfront_est = (
            required_upfront_cash
            if required_upfront_cash is not None
            else (property_input.agreement_value_inr - loan_est + financing_input.interiors_and_misc_inr)
        )
        if profile.total_liquid_savings_inr > 0 and (upfront_est / profile.total_liquid_savings_inr) > 0.85:
            issues.append(
                ValidationIssue(
                    "total_liquid_savings_inr",
                    "warning",
                    "High concentration risk: Upfront cash consumes more than 85% of available liquid savings.",
                )
            )
        elif profile.total_liquid_savings_inr == 0 and upfront_est > 0:
            issues.append(
                ValidationIssue(
                    "total_liquid_savings_inr",
                    "warning",
                    "High concentration risk: Available liquid savings are zero relative to required upfront cash.",
                )
            )

    return issues


def has_blocking_errors(issues: list[ValidationIssue]) -> bool:
    return any(issue.severity == "error" for issue in issues)
