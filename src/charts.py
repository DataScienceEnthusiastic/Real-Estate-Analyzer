from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.models import (
    AcquisitionCostBreakdown,
    CashFlowYear,
    ScenarioMatrixResult,
    UnderwritingResult,
)


def format_inr(value: float, precision: int = 2) -> str:
    """Formats values in standard Indian denominations (Crores, Lakhs, or Thousands)."""
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 10_000_000.0:
        cr = abs_val / 10_000_000.0
        return f"{sign}₹{cr:.{precision}f} Cr"
    elif abs_val >= 100_000.0:
        lakh = abs_val / 100_000.0
        return f"{sign}₹{lakh:.{precision}f} L"
    elif abs_val >= 1_000.0:
        return f"{sign}₹{abs_val:,.0f}"
    else:
        return f"{sign}₹{abs_val:.{precision}f}"


def _apply_inr_yaxis(fig: go.Figure, values: list[float], n_ticks: int = 6) -> None:
    """Sets clean Indian Rupee (₹L / ₹Cr) tick labels on the primary Y-axis."""
    finite = [float(v) for v in values if v is not None and not (np.isnan(v) or np.isinf(v))]
    if not finite:
        return
    lo, hi = min(0.0, min(finite)), max(0.0, max(finite))
    if abs(hi - lo) < 1_000.0:
        return
    tick_vals = np.linspace(lo, hi, n_ticks)
    fig.update_yaxes(
        tickmode="array",
        tickvals=tick_vals.tolist(),
        ticktext=[format_inr(v, precision=1) for v in tick_vals],
    )


def _apply_inr_xaxis(fig: go.Figure, values: list[float], n_ticks: int = 5) -> None:
    """Sets clean Indian Rupee (₹L / ₹Cr) tick labels on the X-axis."""
    finite = [float(v) for v in values if v is not None and not (np.isnan(v) or np.isinf(v))]
    if not finite:
        return
    lo, hi = min(0.0, min(finite)), max(0.0, max(finite))
    if abs(hi - lo) < 1_000.0:
        return
    tick_vals = np.linspace(lo, hi * 1.15, n_ticks)
    fig.update_xaxes(
        tickmode="array",
        tickvals=tick_vals.tolist(),
        ticktext=[format_inr(v, precision=1) for v in tick_vals],
    )


def create_acquisition_waterfall_chart(acquisition: AcquisitionCostBreakdown) -> go.Figure:
    """Generates an executive waterfall chart for statutory and all-in property acquisition costs."""
    labels = ["Agreement Value", "Stamp Duty", "Registration Fee"]
    values = [
        acquisition.agreement_value_inr,
        acquisition.stamp_duty_inr,
        acquisition.registration_fee_inr,
    ]

    if acquisition.gst_inr > 0:
        labels.append("GST")
        values.append(acquisition.gst_inr)

    if acquisition.buy_brokerage_inr > 0:
        labels.append("Brokerage (+GST)")
        values.append(acquisition.buy_brokerage_inr)

    if acquisition.interiors_and_misc_inr > 0:
        labels.append("Interiors & Misc")
        values.append(acquisition.interiors_and_misc_inr)

    labels.append("All-In Total")
    values.append(acquisition.all_in_acquisition_cost)

    measure = ["relative"] * (len(labels) - 1) + ["total"]
    text_labels = [format_inr(v) for v in values]

    fig = go.Figure(
        go.Waterfall(
            name="Acquisition Costs",
            orientation="v",
            measure=measure,
            x=labels,
            textposition="outside",
            text=text_labels,
            textfont={"color": "#f8fafc", "size": 11, "family": "Inter, system-ui, sans-serif"},
            y=values,
            connector={"line": {"color": "#475569", "width": 1.5}},
            decreasing={"marker": {"color": "#f43f5e"}},
            increasing={"marker": {"color": "#38bdf8"}},
            totals={"marker": {"color": "#34d399"}},
            hovertemplate="<b>%{x}</b><br>Amount: %{text}<extra></extra>",
        )
    )

    fig.update_layout(
        title={"text": "<b>Total Cost Breakdown (Price + Taxes + Fees)</b>", "font": {"size": 16, "color": "#f8fafc"}},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 30, "t": 50, "b": 30},
        yaxis={
            "title": "Amount (₹)",
            "tickformat": ",.0f",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        xaxis={"title": "", "color": "#94a3b8", "tickfont": {"color": "#cbd5e1", "size": 11}},
        showlegend=False,
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=380,
    )
    _apply_inr_yaxis(fig, values)
    return fig


def create_cash_flow_trajectory_chart(annual_cfs: list[CashFlowYear]) -> go.Figure:
    """Generates a combined bar and line chart of annual net cash flows and cumulative deficit/surplus."""
    years = [f"Yr {cf.year}" for cf in annual_cfs]
    cfs = [cf.net_cash_flow for cf in annual_cfs]

    cumulative_drain: list[float] = []
    cum = 0.0
    for cf in cfs:
        cum += cf
        cumulative_drain.append(cum)

    colors = ["#34d399" if cf >= 0 else "#f43f5e" for cf in cfs]
    text_cfs = [format_inr(cf) for cf in cfs]
    monthly_cfs = [format_inr(cf / 12.0) for cf in cfs]

    fig = go.Figure()

    # Annual bar chart
    fig.add_trace(
        go.Bar(
            x=years,
            y=cfs,
            name="Yearly Pocket Surplus / Deficit",
            marker_color=colors,
            text=text_cfs,
            customdata=monthly_cfs,
            textposition="auto",
            textfont={"color": "#ffffff", "size": 11, "family": "Inter, system-ui, sans-serif"},
            hovertemplate="<b>%{x} Cash Flow</b>: %{text} (<b>%{customdata}/mo</b>)<extra></extra>",
        )
    )

    # Cumulative line chart
    fig.add_trace(
        go.Scatter(
            x=years,
            y=cumulative_drain,
            name="Cumulative Cash Put In / Out",
            mode="lines+markers",
            line={"color": "#818cf8", "width": 3},
            marker={"size": 7, "color": "#a5b4fc"},
            hovertemplate="<b>%{x} Cumulative</b>: INR %{y:,.0f}<extra></extra>",
        )
    )

    # Mark first year where property turns cash-flow positive
    breakeven_idx = next((idx for idx, cf in enumerate(cfs) if cf >= 0.0), None)
    if breakeven_idx is not None:
        fig.add_vline(x=breakeven_idx, line_dash="dash", line_color="#34d399", line_width=1.5)
        fig.add_annotation(
            x=years[breakeven_idx],
            y=1.0,
            yref="paper",
            text=f"✓ Rent Covers EMI (Yr {annual_cfs[breakeven_idx].year})",
            showarrow=False,
            yshift=10,
            font={"size": 10.5, "color": "#34d399", "family": "Inter, system-ui, sans-serif"},
        )

    fig.update_layout(
        title={"text": "<b>Yearly Rent vs. EMI (Cash Flow Over Time)</b>", "font": {"size": 16, "color": "#f8fafc"}},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 30, "t": 60, "b": 30},
        yaxis={
            "title": "INR",
            "tickformat": ",.0f",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        xaxis={"color": "#94a3b8", "tickfont": {"color": "#cbd5e1", "size": 11}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#cbd5e1", "size": 11},
            "bgcolor": "rgba(17, 24, 39, 0.7)",
        },
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=360,
    )
    _apply_inr_yaxis(fig, cfs + cumulative_drain)
    return fig


def create_amortization_chart(
    annual_sched: list[dict[str, float]],
    show_balance_axis: bool = True,
) -> go.Figure:
    """Visualizes principal vs interest amortisation, with optional loan balance second y-axis."""
    years = [f"Yr {row['year']}" for row in annual_sched]
    interest = [row["interest_paid"] for row in annual_sched]
    principal = [row["principal_paid"] for row in annual_sched]
    balance = [row["closing_balance"] for row in annual_sched]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=years,
            y=principal,
            name="Principal Paid",
            marker_color="#38bdf8",
            hovertemplate="Principal: INR %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=years,
            y=interest,
            name="Interest Paid",
            marker_color="#fbbf24",
            hovertemplate="Interest: INR %{y:,.0f}<extra></extra>",
        )
    )

    if show_balance_axis:
        fig.add_trace(
            go.Scatter(
                x=years,
                y=balance,
                name="Remaining Loan Balance",
                mode="lines+markers",
                line={"color": "#f43f5e", "width": 2.5, "dash": "dot"},
                marker={"size": 6, "color": "#fda4af"},
                yaxis="y2",
                hovertemplate="Loan Balance: INR %{y:,.0f}<extra></extra>",
            )
        )

    # Mark year when principal repayment exceeds interest paid
    crossover_idx = next((idx for idx, row in enumerate(annual_sched) if row["principal_paid"] > row["interest_paid"] and row["principal_paid"] > 0), None)
    if crossover_idx is not None:
        fig.add_vline(x=crossover_idx, line_dash="dash", line_color="#38bdf8", line_width=1.5)
        fig.add_annotation(
            x=years[crossover_idx],
            y=1.0,
            yref="paper",
            text=f"★ Principal > Interest (Yr {annual_sched[crossover_idx]['year']})",
            showarrow=False,
            yshift=10,
            font={"size": 10.5, "color": "#38bdf8", "family": "Inter, system-ui, sans-serif"},
        )

    layout_kwargs: dict = {
        "title": {"text": "<b>How Your Loan Shrinks (Interest vs. Loan Payoff)</b>", "font": {"size": 16, "color": "#f8fafc"}},
        "barmode": "stack",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "margin": {"l": 30, "r": 40 if show_balance_axis else 20, "t": 60, "b": 30},
        "yaxis": {
            "title": "Annual Outflow (INR)",
            "tickformat": ",.0f",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        "xaxis": {"color": "#94a3b8", "tickfont": {"color": "#cbd5e1", "size": 11}},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#cbd5e1", "size": 11},
            "bgcolor": "rgba(17, 24, 39, 0.7)",
        },
        "hoverlabel": {"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        "height": 360,
    }
    if show_balance_axis:
        layout_kwargs["yaxis2"] = {
            "title": "Remaining Debt (INR)",
            "overlaying": "y",
            "side": "right",
            "tickformat": ",.0f",
            "showgrid": False,
            "color": "#f87171",
            "tickfont": {"color": "#f87171", "size": 11},
        }

    fig.update_layout(**layout_kwargs)
    _apply_inr_yaxis(fig, [p + i for p, i in zip(principal, interest)])
    return fig


def create_wealth_trajectory_chart(matrix: ScenarioMatrixResult, holding_period_years: int) -> go.Figure:
    """
    Plots the wealth trajectory comparison:
    Real Estate Base Net Equity vs SBI Fixed Deposit (Post-tax) vs Nifty 50 TRI (Post-tax).
    """
    years = [f"Yr {y}" for y in range(0, holding_period_years + 1)]
    base_res = matrix.base

    # RE Net realizable equity: Year 0 = upfront equity, Year 1..H = net_realizable_equity
    if hasattr(base_res, "net_realizable_equity_trajectory") and base_res.net_realizable_equity_trajectory:
        re_equity = base_res.net_realizable_equity_trajectory
    else:
        re_equity = [base_res.loan.required_upfront_cash] + [cf.net_realizable_equity for cf in base_res.annual_cash_flows]

    fd_wealth = base_res.fd_benchmark.trajectory
    nifty_wealth = base_res.nifty_benchmark.trajectory

    # Worst case RE net realizable equity for downside envelope
    if hasattr(matrix.worst, "net_realizable_equity_trajectory") and matrix.worst.net_realizable_equity_trajectory:
        worst_equity = matrix.worst.net_realizable_equity_trajectory
    else:
        worst_equity = [matrix.worst.loan.required_upfront_cash] + [cf.net_realizable_equity for cf in matrix.worst.annual_cash_flows]

    fig = go.Figure()

    # Worst case envelope
    fig.add_trace(
        go.Scatter(
            x=years,
            y=worst_equity,
            name="Real Estate (Worst Case Stress)",
            mode="lines",
            line={"color": "#f87171", "width": 1.8, "dash": "dash"},
            hovertemplate="RE Worst: INR %{y:,.0f}<extra></extra>",
        )
    )

    # Base case RE
    fig.add_trace(
        go.Scatter(
            x=years,
            y=re_equity,
            name="Real Estate (Base Case)",
            mode="lines+markers",
            line={"color": "#34d399", "width": 3.5},
            marker={"size": 8, "color": "#10b981"},
            hovertemplate="RE Base Equity: INR %{y:,.0f}<extra></extra>",
        )
    )

    # SBI FD
    fig.add_trace(
        go.Scatter(
            x=years,
            y=fd_wealth,
            name="SBI FD (Post-Tax Parity)",
            mode="lines+markers",
            line={"color": "#fbbf24", "width": 2.5, "dash": "dot"},
            marker={"size": 6, "color": "#f59e0b"},
            hovertemplate="SBI FD: INR %{y:,.0f}<extra></extra>",
        )
    )

    # Nifty 50 TRI
    fig.add_trace(
        go.Scatter(
            x=years,
            y=nifty_wealth,
            name="Nifty 50 TRI (Post-Tax Parity)",
            mode="lines+markers",
            line={"color": "#818cf8", "width": 2.5},
            marker={"size": 6, "color": "#6366f1"},
            hovertemplate="Nifty 50: INR %{y:,.0f}<extra></extra>",
        )
    )

    # End-of-line value badges at Year H
    end_points = [
        (re_equity[-1], f"RE Base: {format_inr(re_equity[-1])}", "#34d399"),
        (fd_wealth[-1], f"SBI FD: {format_inr(fd_wealth[-1])}", "#fbbf24"),
        (nifty_wealth[-1], f"Nifty: {format_inr(nifty_wealth[-1])}", "#818cf8"),
    ]
    for val, lbl, col in end_points:
        fig.add_annotation(
            x=years[-1],
            y=val,
            text=f" {lbl}",
            showarrow=False,
            xanchor="left",
            font={"size": 10.5, "color": col, "family": "Inter, system-ui, sans-serif"},
        )

    fig.update_layout(
        title={"text": "<b>Your Wealth Over Time: Property vs. SBI FD vs. Nifty 50</b>", "font": {"size": 16, "color": "#f8fafc"}},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 125, "t": 50, "b": 30},
        yaxis={
            "title": "Net Wealth (INR)",
            "tickformat": ",.0f",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        xaxis={"color": "#94a3b8", "tickfont": {"color": "#cbd5e1", "size": 11}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#cbd5e1", "size": 11},
            "bgcolor": "rgba(17, 24, 39, 0.7)",
        },
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=420,
    )
    _apply_inr_yaxis(fig, list(re_equity) + list(fd_wealth) + list(nifty_wealth) + list(worst_equity))
    return fig


def create_micromarket_scatter_chart(
    merged_df: pd.DataFrame,
    selected_pincode: str,
    selected_bhk: str,
) -> go.Figure:
    """
    Plots interactive scatter across all 43 Pune localities x 4 BHKs:
    Price/sqft carpet equivalent vs implied gross rental yield, sized by ticket price and colored by zone.
    """
    df = merged_df.copy()
    # Filter out null yields for scatter plot display
    plot_df = df.dropna(subset=["implied_gross_rental_yield_pct", "price_per_sqft_carpet_equiv"]).copy()

    plot_df["ticket_cr"] = plot_df["est_ticket_price_inr"] / 10_000_000.0
    plot_df["formatted_ticket"] = plot_df["est_ticket_price_inr"].apply(format_inr)
    plot_df["formatted_rent"] = plot_df["median_monthly_rent"].apply(lambda v: format_inr(v) if pd.notna(v) else "N/A")

    fig = px.scatter(
        plot_df,
        x="price_per_sqft_carpet_equiv",
        y="implied_gross_rental_yield_pct",
        color="pune_zone",
        size="est_ticket_price_inr",
        size_max=22,
        hover_name="locality_name",
        hover_data={
            "bhk": True,
            "pune_zone": True,
            "jurisdiction": True,
            "formatted_ticket": True,
            "price_per_sqft_carpet_equiv": ":,.0f",
            "implied_gross_rental_yield_pct": ":.2f",
            "formatted_rent": True,
            "est_ticket_price_inr": False,
        },
        labels={
            "price_per_sqft_carpet_equiv": "Carpet Price (₹ / sq.ft.)",
            "implied_gross_rental_yield_pct": "Gross Rental Yield (%)",
            "pune_zone": "Pune Zone",
        },
        color_discrete_map={
            "Central": "#c084fc",
            "East": "#38bdf8",
            "West": "#34d399",
            "South": "#fbbf24",
            "North_PCMC": "#fb7185",
        },
    )

    # 4 Quadrant Reference Lines & Plain-English Labels
    med_price = float(plot_df["price_per_sqft_carpet_equiv"].median())
    med_yield = float(plot_df["implied_gross_rental_yield_pct"].median())
    fig.add_vline(x=med_price, line_dash="dot", line_color="#475569", line_width=1.2)
    fig.add_hline(y=med_yield, line_dash="dot", line_color="#475569", line_width=1.2)

    x_min, x_max = float(plot_df["price_per_sqft_carpet_equiv"].min()), float(plot_df["price_per_sqft_carpet_equiv"].max())
    y_min, y_max = float(plot_df["implied_gross_rental_yield_pct"].min()), float(plot_df["implied_gross_rental_yield_pct"].max())
    quadrants = [
        (x_min, y_max, "💎 SWEET SPOT (High Yield + Fair Price)", "#34d399", "left", "top"),
        (x_max, y_max, "🏢 High Yield, Premium Price", "#38bdf8", "right", "top"),
        (x_min, y_min, "🏠 Affordable, Lower Rent", "#fbbf24", "left", "bottom"),
        (x_max, y_min, "⚠️ Expensive & Low Yield", "#f87171", "right", "bottom"),
    ]
    for qx, qy, qtxt, qcol, xanc, yanc in quadrants:
        fig.add_annotation(
            x=qx, y=qy, text=qtxt, showarrow=False,
            xanchor=xanc, yanchor=yanc,
            font={"size": 10.5, "color": qcol, "family": "Inter, system-ui, sans-serif"},
            bgcolor="rgba(11, 15, 25, 0.65)",
            borderpad=3,
        )

    # Highlight currently selected unit
    pincode_clean = str(selected_pincode).strip().zfill(6)
    sel = plot_df[(plot_df["pincode"] == pincode_clean) & (plot_df["bhk"] == selected_bhk)]
    if not sel.empty:
        row = sel.iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[row["price_per_sqft_carpet_equiv"]],
                y=[row["implied_gross_rental_yield_pct"]],
                mode="markers+text",
                name="SELECTED DEAL",
                text=[f"★ {row['locality_name']} ({row['bhk']})"],
                textposition="top center",
                textfont={"size": 13, "color": "#facc15", "family": "Inter, system-ui, sans-serif"},
                marker={
                    "size": 26,
                    "color": "#facc15",
                    "symbol": "star",
                    "line": {"color": "#ffffff", "width": 2.5},
                },
                hovertemplate=(
                    f"<b>SELECTED DEAL: {row['locality_name']} ({row['bhk']})</b><br>"
                    f"Price/sqft: ₹{row['price_per_sqft_carpet_equiv']:,.0f}<br>"
                    f"Gross Yield: {row['implied_gross_rental_yield_pct']:.2f}%<br>"
                    f"Ticket: {format_inr(row['est_ticket_price_inr'])}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title={"text": "<b>Pune Areas: Rental Return vs. Asking Price</b>", "font": {"size": 16, "color": "#f8fafc"}},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 30, "t": 50, "b": 30},
        xaxis={
            "title": "Carpet Price (₹ / sq.ft.)",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "tickformat": ",.0f",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        yaxis={
            "title": "Gross Rental Yield (%)",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "ticksuffix": "%",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#cbd5e1", "size": 11},
            "bgcolor": "rgba(17, 24, 39, 0.7)",
        },
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=500,
    )
    return fig


def sensitivity_table(
    irr_grid: np.ndarray,
    appr_axis: np.ndarray,
    esc_axis: np.ndarray,
    current_irr: Optional[float] = None,
    current_appr_pct: Optional[float] = None,
    current_esc_pct: Optional[float] = None,
    fd_rate_pct: Optional[float] = None,
    target_hurdle_pct: Optional[float] = None,
):
    """
    Returns a color-graded pandas Styler table of expected annual returns (%)
    across property price growth (rows) and rent growth (columns), keeping exact
    numbers readable, anchoring color scale to FD/Target hurdles when supplied,
    and highlighting the user's current combination with a star.
    """
    appr_desc = np.asarray(appr_axis, dtype=float)[::-1]
    esc_vals = np.asarray(esc_axis, dtype=float)
    grid_desc = np.round(np.asarray(irr_grid, dtype=float)[::-1, :], 1)

    row_labels = [f"{a:.1f}% Price" for a in appr_desc]
    col_labels = [f"{e:.1f}% Rent" for e in esc_vals]

    df = pd.DataFrame(grid_desc, index=row_labels, columns=col_labels)
    df.index.name = "Price Growth / yr"

    # Locate the "YOU ARE HERE" cell matching the user's current deal assumptions
    target_row_label: Optional[str] = None
    target_col_label: Optional[str] = None
    if current_appr_pct is not None and current_esc_pct is not None:
        r_idx = int(np.argmin(np.abs(appr_desc - float(current_appr_pct))))
        c_idx = int(np.argmin(np.abs(esc_vals - float(current_esc_pct))))
        target_row_label = row_labels[r_idx]
        target_col_label = col_labels[c_idx]
    elif current_irr is not None and not np.all(np.isnan(grid_desc)):
        flat_idx = int(np.nanargmin(np.abs(grid_desc - float(current_irr))))
        r_idx, c_idx = divmod(flat_idx, grid_desc.shape[1])
        target_row_label = row_labels[r_idx]
        target_col_label = col_labels[c_idx]

    grad_kwargs: dict = {"cmap": "RdYlGn", "axis": None}
    if fd_rate_pct is not None and target_hurdle_pct is not None:
        finite_vals = grid_desc[~np.isnan(grid_desc)]
        grid_hi = float(np.max(finite_vals)) if finite_vals.size > 0 else target_hurdle_pct + 4.0
        grad_kwargs["vmin"] = max(-2.0, float(fd_rate_pct) - 2.0)
        grad_kwargs["vmax"] = max(float(target_hurdle_pct) + 4.0, min(grid_hi, float(target_hurdle_pct) + 8.0))

    styler = df.style.background_gradient(**grad_kwargs)
    styler = styler.format(lambda v: "N/A" if pd.isna(v) else f"{v:.1f}%", na_rep="N/A")

    if target_row_label is not None and target_col_label is not None:
        def _highlight_you_are_here(data: pd.DataFrame) -> pd.DataFrame:
            styles = pd.DataFrame("", index=data.index, columns=data.columns)
            styles.loc[target_row_label, target_col_label] = (
                "border: 3px solid #facc15; "
                "font-weight: 900; "
                "background-color: #fef08a; "
                "color: #0f172a;"
            )
            return styles

        styler = styler.apply(_highlight_you_are_here, axis=None)
        styler = styler.format(
            lambda v: "★ N/A" if pd.isna(v) else f"★ {v:.1f}%",
            subset=pd.IndexSlice[[target_row_label], [target_col_label]],
        )

    return styler


def create_sensitivity_heatmap(
    appr_vals_pct: np.ndarray,
    esc_vals_pct: np.ndarray,
    irr_matrix: np.ndarray,
    current_appr_pct: Optional[float] = None,
    current_esc_pct: Optional[float] = None,
) -> go.Figure:
    """Heat-map of equity IRR across appreciation × rent escalation."""
    zmin = float(np.nanmin(irr_matrix)) if not np.all(np.isnan(irr_matrix)) else 0.0
    zmax = float(np.nanmax(irr_matrix)) if not np.all(np.isnan(irr_matrix)) else 1.0
    
    # High-contrast color scale: Red (loss/low) -> Amber -> Green (high returns)
    colorscale = [
        [0.0, "#991b1b"],
        [0.2, "#dc2626"],
        [0.4, "#f59e0b"],
        [0.6, "#84cc16"],
        [0.8, "#10b981"],
        [1.0, "#059669"],
    ]

    fig = go.Figure(
        go.Heatmap(
            x=esc_vals_pct,
            y=appr_vals_pct,
            z=irr_matrix,
            colorscale=colorscale,
            zmid=0.0,
            zmin=zmin,
            zmax=zmax,
            colorbar={
                "title": {"text": "Equity IRR (%)", "font": {"color": "#f8fafc", "size": 12}},
                "tickformat": ".1f",
                "tickfont": {"color": "#94a3b8", "size": 11},
            },
            hovertemplate="Appreciation %{y:.1f}% · Rent esc. %{x:.1f}%<br>IRR: <b>%{z:.2f}%</b><extra></extra>",
        )
    )
    if current_appr_pct is not None and current_esc_pct is not None:
        fig.add_trace(
            go.Scatter(
                x=[current_esc_pct],
                y=[current_appr_pct],
                mode="markers+text",
                text=["★ YOU ARE HERE"],
                textposition="top center",
                textfont={"size": 11, "color": "#ffffff", "family": "Inter, system-ui, sans-serif"},
                marker={"size": 16, "color": "#facc15", "symbol": "star", "line": {"color": "#0f172a", "width": 2}},
                showlegend=False,
                hovertemplate=f"<b>Your Current Deal</b><br>Appreciation: {current_appr_pct:.2f}%<br>Rent Growth: {current_esc_pct:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        title={"text": "<b>Annual Return % at Different Price & Rent Growth Rates</b>",
               "font": {"size": 16, "color": "#f8fafc"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 30, "t": 50, "b": 60},
        xaxis={
            "title": "Rent Escalation (%)",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        yaxis={
            "title": "Annual Appreciation (%)",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=460,
    )
    return fig


def create_tornado_chart(items: list[dict]) -> go.Figure:
    """Tornado / impact chart of single-driver IRR swings."""
    base_val = items[0]["base"] if items else 0.0
    fig = go.Figure()
    for it in items:
        fig.add_trace(
            go.Bar(
                y=[it["label"]],
                x=[it["high"] - it["low"]],
                base=[it["low"]],
                orientation="h",
                marker_color="#38bdf8",
                opacity=0.85,
                text=[f"{it['low']:.1f}% ↔ {it['high']:.1f}%"],
                textposition="outside",
                textfont={"color": "#f8fafc", "size": 11, "family": "Inter, system-ui, sans-serif"},
                hovertemplate=f"<b>{it['label']}</b><br>Low: {it['low']:.2f}% → High: {it['high']:.2f}%<extra></extra>",
            )
        )
    fig.add_vline(x=base_val, line_dash="dash", line_color="#f8fafc", line_width=2)
    fig.add_annotation(
        x=base_val, y=1.05, text=f"Base IRR {base_val:.2f}%",
        showarrow=False, font={"size": 11, "color": "#f8fafc", "family": "Inter, system-ui, sans-serif"},
        xanchor="left", yanchor="bottom",
    )
    fig.update_layout(
        barmode="overlay",
        title={"text": "<b>What Moves Your Profit Most? (Impact on Annual Return)</b>",
               "font": {"size": 16, "color": "#f8fafc"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 40, "t": 50, "b": 30},
        xaxis={
            "title": "Annual Return (%)",
            "ticksuffix": "%",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        yaxis={"autorange": "reversed", "color": "#f8fafc", "tickfont": {"color": "#f8fafc", "size": 11}},
        showlegend=False,
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=300,
    )
    return fig


def create_expected_value_chart(ev) -> go.Figure:
    """Bar chart of terminal wealth across Best / Base / Worst / Expected."""
    labels = ["Bad Market (Worst)", "Realistic Base", "Optimistic (Best)", "★ Probability-Weighted Avg"]
    values = [
        ev.worst_terminal_wealth,
        ev.base_terminal_wealth,
        ev.best_terminal_wealth,
        ev.expected_terminal_wealth,
    ]
    colors = ["#f43f5e", "#38bdf8", "#34d399", "#a855f7"]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[format_inr(v) for v in values],
            textposition="outside",
            textfont={"color": "#f8fafc", "size": 12, "family": "Inter, system-ui, sans-serif"},
            hovertemplate="%{y}: <b>%{text}</b><extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": "<b>Expected Cash In Hand Across Market Scenarios</b>",
               "font": {"size": 16, "color": "#f8fafc"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 10, "r": 70, "t": 50, "b": 30},
        xaxis={
            "title": "Final Cash In Hand (₹)",
            "tickformat": ",.0f",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        yaxis={"autorange": "reversed", "color": "#f8fafc", "tickfont": {"color": "#f8fafc", "size": 12}},
        showlegend=False,
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=280,
    )
    _apply_inr_xaxis(fig, values)
    return fig


def _format_inr_tick(val: float) -> str:
    """Formats numeric values into concise INR tick labels for charts (e.g., INR 1.2 Cr, INR 40 L)."""
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 10_000_000:
        cr = abs_v / 10_000_000
        return f"{sign}INR {cr:.2f}".rstrip("0").rstrip(".") + " Cr"
    elif abs_v >= 100_000:
        lakh = abs_v / 100_000
        return f"{sign}INR {lakh:.1f}".rstrip("0").rstrip(".") + " L"
    elif abs_v >= 1_000:
        k = abs_v / 1_000
        return f"{sign}INR {k:.0f}k"
    else:
        return f"{sign}INR {abs_v:.0f}"


def prepare_fig_for_pdf(fig: go.Figure) -> go.Figure:
    """Prepares a Plotly Figure for high-resolution, unclipped PDF export with calibrated margins and typography."""
    fig_pdf = go.Figure(fig)

    title_text = ""
    if fig_pdf.layout.title and fig_pdf.layout.title.text:
        title_text = str(fig_pdf.layout.title.text)

    is_tornado = "Tornado" in title_text or any(
        isinstance(t, go.Bar) and getattr(t, "orientation", None) == "h" and "↔" in str(getattr(t, "text", ""))
        for t in fig_pdf.data
    )
    is_expected_value = "Expected" in title_text or "Terminal Wealth" in title_text or any(
        isinstance(t, go.Bar) and getattr(t, "orientation", None) == "h" and any("Expected" in str(lbl) for lbl in (getattr(t, "y", None) or []))
        for t in fig_pdf.data
    )
    is_waterfall = "Acquisition" in title_text or any(isinstance(t, go.Waterfall) for t in fig_pdf.data)

    if is_tornado or is_expected_value:
        fig_pdf.update_layout(
            width=960,
            height=480,
            paper_bgcolor="#0f172a",
            plot_bgcolor="#111827",
            font={"family": "Helvetica, Arial, sans-serif", "color": "#f8fafc", "size": 11},
            margin=dict(l=180, r=85, t=75, b=60),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        )
        max_x = 0.0
        for t in fig_pdf.data:
            x_vals = getattr(t, "x", None)
            base_vals = getattr(t, "base", None)
            if x_vals is not None:
                for idx, x_val in enumerate(x_vals):
                    try:
                        b = base_vals[idx] if (base_vals is not None and idx < len(base_vals)) else (base_vals or 0.0)
                        max_x = max(max_x, float(b) + float(x_val))
                    except Exception:
                        max_x = max(max_x, float(x_val))
        if max_x > 0:
            fig_pdf.update_xaxes(range=[0, max_x * 1.18])
            if max_x >= 100_000:
                tick_vals = np.linspace(0, max_x * 1.18, 6)
                fig_pdf.update_xaxes(
                    tickmode="array",
                    tickvals=tick_vals.tolist(),
                    ticktext=[_format_inr_tick(v) for v in tick_vals],
                )
    else:
        fig_pdf.update_layout(
            width=960,
            height=480,
            paper_bgcolor="#0f172a",
            plot_bgcolor="#111827",
            font={"family": "Helvetica, Arial, sans-serif", "color": "#f8fafc", "size": 11},
            margin=dict(l=115, r=65, t=95, b=85),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        )
        if is_waterfall:
            fig_pdf.update_layout(
                title={"text": "<b>All-In Acquisition Cost Waterfall</b>", "font": {"size": 16, "color": "#f8fafc"}}
            )

        max_y = 0.0
        min_y = 0.0
        for t in fig_pdf.data:
            y_vals = getattr(t, "y", None)
            if y_vals is not None:
                for y_val in y_vals:
                    try:
                        f_y = float(y_val)
                        max_y = max(max_y, f_y)
                        min_y = min(min_y, f_y)
                    except Exception:
                        pass
        if max_y >= 100_000:
            start_y = 0.0 if min_y >= 0 else min_y
            tick_vals = np.linspace(start_y, max_y, 6)
            fig_pdf.update_yaxes(
                tickmode="array",
                tickvals=tick_vals.tolist(),
                ticktext=[_format_inr_tick(v) for v in tick_vals],
            )

    return fig_pdf


def create_buy_vs_rent_chart(bvr: dict) -> go.Figure:
    """Renders a 2-line wealth trend comparing Buying Home vs. Keeping Renting & Investing."""
    years = [f"Yr {y}" for y in bvr["years"]]
    buy_vals = bvr["buy_trajectory"]
    rent_vals = bvr["rent_invest_trajectory"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years,
            y=buy_vals,
            name="Buy Home (Net Property Value)",
            mode="lines+markers",
            line={"color": "#34d399", "width": 3.5},
            marker={"size": 7, "color": "#10b981"},
            hovertemplate="Buy Home: INR %{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=rent_vals,
            name="Keep Renting & Invest Savings",
            mode="lines+markers",
            line={"color": "#38bdf8", "width": 3.0, "dash": "dot"},
            marker={"size": 7, "color": "#0284c7"},
            hovertemplate="Rent & Invest: INR %{y:,.0f}<extra></extra>",
        )
    )

    for val, lbl, col in [
        (buy_vals[-1], f"Buy: {format_inr(buy_vals[-1])}", "#34d399"),
        (rent_vals[-1], f"Rent: {format_inr(rent_vals[-1])}", "#38bdf8"),
    ]:
        fig.add_annotation(
            x=years[-1],
            y=val,
            text=f" {lbl}",
            showarrow=False,
            xanchor="left",
            font={"size": 10.5, "color": col, "family": "Inter, system-ui, sans-serif"},
        )

    fig.update_layout(
        title={"text": "<b>Buy vs. Keep Renting & Invest Your Savings</b>", "font": {"size": 16, "color": "#f8fafc"}},
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin={"l": 30, "r": 120, "t": 50, "b": 30},
        yaxis={
            "title": "Net Wealth (INR)",
            "tickformat": ",.0f",
            "gridcolor": "#1e293b",
            "zerolinecolor": "#334155",
            "color": "#94a3b8",
            "tickfont": {"color": "#94a3b8", "size": 11},
        },
        xaxis={"color": "#94a3b8", "tickfont": {"color": "#cbd5e1", "size": 11}},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": "#cbd5e1", "size": 11},
            "bgcolor": "rgba(17, 24, 39, 0.7)",
        },
        hoverlabel={"bgcolor": "#1e293b", "font": {"color": "#ffffff", "family": "Inter, system-ui, sans-serif"}},
        height=390,
    )
    _apply_inr_yaxis(fig, buy_vals + rent_vals)
    return fig

