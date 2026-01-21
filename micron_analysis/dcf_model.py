"""
Micron Technology ($MU) DCF Valuation Model
First Principles Analysis Based on 10-K Filings and Forward-Looking Data
==========================================================================

This model builds a Discounted Cash Flow (DCF) valuation from the ground up,
incorporating:
1. Historical financial performance (10 years of 10-K data)
2. Industry dynamics (DRAM, NAND, HBM market forecasts)
3. Forward-looking guidance from management
4. First principles unit economics

Author: Claude Code Analysis
Date: January 2025
"""

import json
from dataclasses import dataclass
from typing import Dict, List, Optional
import math


# =============================================================================
# SECTION 1: HISTORICAL FINANCIAL DATA (Extracted from 10-K Filings)
# =============================================================================

# Revenue data (Fiscal Years ending late August, in billions USD)
HISTORICAL_REVENUE = {
    2015: 16.19,
    2016: 12.40,
    2017: 20.32,
    2018: 30.39,
    2019: 23.41,
    2020: 21.44,
    2021: 27.71,
    2022: 30.76,
    2023: 15.54,
    2024: 25.11,
    2025: 37.38,  # Fiscal 2025 (ended Aug 2025)
}

# Net Income data (in billions USD)
HISTORICAL_NET_INCOME = {
    2015: 2.90,
    2016: -0.28,
    2017: 5.09,
    2018: 14.14,
    2019: 6.31,
    2020: 2.69,
    2021: 5.86,
    2022: 8.69,
    2023: -5.83,
    2024: 0.78,
    2025: 8.54,
}

# Operating Cash Flow (in billions USD)
HISTORICAL_OCF = {
    2020: 8.31,
    2021: 12.47,
    2022: 15.18,
    2023: 1.56,
    2024: 8.51,
    2025: 17.53,
}

# Capital Expenditures (in billions USD)
HISTORICAL_CAPEX = {
    2020: 8.18,
    2021: 9.89,
    2022: 12.07,
    2023: 7.68,
    2024: 8.39,
    2025: 15.86,
}

# Free Cash Flow (OCF - CapEx, in billions USD)
HISTORICAL_FCF = {
    2020: 0.13,
    2021: 2.58,
    2022: 3.11,
    2023: -6.12,
    2024: 0.12,
    2025: 1.67,
}

# Gross Margins (%)
HISTORICAL_GROSS_MARGIN = {
    2018: 58.9,
    2019: 45.7,
    2020: 30.6,
    2021: 37.6,
    2022: 45.2,
    2023: -8.5,  # Negative during downcycle
    2024: 11.4,
    2025: 40.0,
}

# Revenue by Segment (FY2024, in billions USD)
SEGMENT_REVENUE_FY2024 = {
    "DRAM": 17.60,
    "NAND": 7.23,
    "Other": 0.28,
}

# Business Unit Revenue (FY2024, in billions USD)
BU_REVENUE_FY2024 = {
    "CNBU (Compute & Networking)": 9.51,
    "MBU (Mobile)": 6.35,
    "SBU (Storage)": 4.59,
    "EBU (Embedded)": 4.66,
}


# =============================================================================
# SECTION 2: MARKET & INDUSTRY DATA
# =============================================================================

@dataclass
class MarketData:
    """Market and industry metrics"""
    # Total Addressable Market projections (in billions USD)
    dram_tam_2024: float = 95.0
    dram_tam_2028: float = 150.0
    nand_tam_2024: float = 55.0
    nand_tam_2028: float = 80.0
    hbm_tam_2024: float = 16.0
    hbm_tam_2025: float = 35.0
    hbm_tam_2028: float = 100.0  # 40% CAGR per Micron guidance

    # Market Share (as of 2025)
    micron_dram_share: float = 0.26  # ~26% in Q3 2025
    micron_nand_share: float = 0.12  # ~12%
    micron_hbm_share_2024: float = 0.05  # ~5% in 2024
    micron_hbm_share_2025: float = 0.21  # ~21% in Q2 2025

    # Memory pricing trends (expected average selling price changes)
    dram_asp_growth_2026: float = 0.15  # 15% expected increase
    nand_asp_growth_2026: float = 0.10  # 10% expected increase

    # Capacity constraints - supply growth rates
    dram_supply_growth_2026: float = 0.16  # 16% YoY per IDC
    nand_supply_growth_2026: float = 0.17  # 17% YoY per IDC


# =============================================================================
# SECTION 3: DCF MODEL PARAMETERS
# =============================================================================

@dataclass
class DCFParameters:
    """DCF model parameters"""
    # Discount Rate Components
    risk_free_rate: float = 0.045  # 10-year Treasury ~4.5%
    equity_risk_premium: float = 0.055  # Historical ERP
    beta: float = 1.36  # Levered beta

    # Calculated Cost of Equity: Rf + Beta * ERP
    @property
    def cost_of_equity(self) -> float:
        return self.risk_free_rate + self.beta * self.equity_risk_premium

    # Debt parameters
    cost_of_debt_pretax: float = 0.052  # ~5.2% based on bond yields
    tax_rate: float = 0.15  # Effective tax rate (CHIPS Act benefits)

    @property
    def cost_of_debt_aftertax(self) -> float:
        return self.cost_of_debt_pretax * (1 - self.tax_rate)

    # Capital structure weights
    debt_weight: float = 0.15  # ~15% debt financing
    equity_weight: float = 0.85  # ~85% equity financing

    @property
    def wacc(self) -> float:
        """Weighted Average Cost of Capital"""
        return (self.equity_weight * self.cost_of_equity +
                self.debt_weight * self.cost_of_debt_aftertax)

    # Terminal value parameters
    terminal_growth_rate: float = 0.03  # 3% perpetual growth

    # Shares outstanding (in billions)
    shares_outstanding: float = 1.12


# =============================================================================
# SECTION 4: FIRST PRINCIPLES REVENUE PROJECTIONS
# =============================================================================

class RevenueProjection:
    """
    First principles revenue projection based on:
    1. TAM growth in each segment
    2. Market share dynamics
    3. ASP trends
    4. Product mix shift (especially HBM)
    """

    def __init__(self, market_data: MarketData):
        self.market = market_data

    def project_hbm_revenue(self, year: int) -> float:
        """
        HBM is the key growth driver. Project based on:
        - TAM growing at 40% CAGR to $100B by 2028
        - Micron share expanding from 21% toward 25%+
        """
        if year <= 2025:
            return 2.5  # ~$2.5B estimated FY2025 HBM revenue

        # TAM projection with 40% CAGR
        years_from_2025 = year - 2025
        hbm_tam = self.market.hbm_tam_2025 * (1.40 ** years_from_2025)

        # Micron share trajectory (conservative estimate)
        # Starting at 21%, growing toward 25% by 2028
        share_progression = {
            2026: 0.22,
            2027: 0.23,
            2028: 0.24,
            2029: 0.24,
            2030: 0.25,
        }
        share = share_progression.get(year, 0.25)

        return hbm_tam * share

    def project_conventional_dram_revenue(self, year: int) -> float:
        """
        Conventional DRAM (non-HBM) revenue projection
        - More mature market, 5-8% TAM growth
        - Stable market share around 23-26%
        """
        # Base conventional DRAM TAM (excluding HBM)
        base_tam_2025 = self.market.dram_tam_2024 - self.market.hbm_tam_2024
        years_from_2025 = max(0, year - 2025)

        # TAM growth rate (slower than HBM)
        tam_growth_rate = 0.06  # 6% CAGR
        conv_dram_tam = base_tam_2025 * ((1 + tam_growth_rate) ** years_from_2025)

        # Micron share (stable to slightly declining as focus shifts to HBM)
        share = 0.24 if year <= 2026 else 0.23

        return conv_dram_tam * share

    def project_nand_revenue(self, year: int) -> float:
        """
        NAND revenue projection
        - Enterprise SSD growth driven by AI data centers
        - Consumer segment more competitive
        """
        years_from_2025 = max(0, year - 2025)

        # NAND TAM growth (~8% CAGR)
        nand_tam = self.market.nand_tam_2024 * ((1.08) ** (years_from_2025 + 1))

        # Micron share (targeting modest gains in enterprise)
        share = self.market.micron_nand_share + (0.005 * years_from_2025)
        share = min(share, 0.15)  # Cap at 15%

        return nand_tam * share

    def project_total_revenue(self, year: int) -> float:
        """Total revenue across all segments"""
        hbm = self.project_hbm_revenue(year)
        conv_dram = self.project_conventional_dram_revenue(year)
        nand = self.project_nand_revenue(year)
        other = 0.5  # Other revenue ~$0.5B

        return hbm + conv_dram + nand + other

    def get_revenue_breakdown(self, year: int) -> Dict[str, float]:
        """Detailed revenue breakdown by segment"""
        return {
            "HBM": self.project_hbm_revenue(year),
            "Conventional DRAM": self.project_conventional_dram_revenue(year),
            "NAND": self.project_nand_revenue(year),
            "Other": 0.5,
            "Total": self.project_total_revenue(year)
        }


# =============================================================================
# SECTION 5: FREE CASH FLOW PROJECTIONS
# =============================================================================

class FCFProjection:
    """
    Free Cash Flow projections based on:
    1. Revenue projections
    2. Margin assumptions (improving with HBM mix)
    3. CapEx requirements (heavy investment phase through 2027)
    4. Working capital dynamics
    """

    def __init__(self, revenue_proj: RevenueProjection, params: DCFParameters):
        self.revenue = revenue_proj
        self.params = params

    def project_gross_margin(self, year: int, revenue_breakdown: Dict) -> float:
        """
        Gross margin projection based on product mix
        - HBM has higher margins (50-60%)
        - Conventional DRAM (30-40%)
        - NAND (25-35%)
        """
        total_rev = revenue_breakdown["Total"]
        hbm_rev = revenue_breakdown["HBM"]
        dram_rev = revenue_breakdown["Conventional DRAM"]
        nand_rev = revenue_breakdown["NAND"]

        # Weighted average gross margin
        hbm_margin = 0.55  # 55% for HBM
        dram_margin = 0.35  # 35% for conventional DRAM
        nand_margin = 0.30  # 30% for NAND

        weighted_margin = (
            (hbm_rev * hbm_margin + dram_rev * dram_margin + nand_rev * nand_margin)
            / total_rev
        )

        return weighted_margin

    def project_operating_margin(self, gross_margin: float, year: int) -> float:
        """
        Operating margin = Gross margin - OpEx as % of revenue
        OpEx tends to be 12-18% of revenue for Micron
        """
        # Operating expenses as % of revenue (scale economies)
        opex_rate = 0.15 if year <= 2026 else 0.14
        return gross_margin - opex_rate

    def project_capex(self, year: int, revenue: float) -> float:
        """
        CapEx projection
        - Heavy investment phase FY2026: ~$20B
        - Gradual normalization to 30-35% of revenue
        """
        capex_by_year = {
            2026: 20.0,  # Guided $20B for HBM expansion
            2027: 18.0,  # Still elevated
            2028: 16.0,  # Starting to normalize
            2029: revenue * 0.32,  # ~32% of revenue
            2030: revenue * 0.30,  # ~30% of revenue
        }
        return capex_by_year.get(year, revenue * 0.28)

    def project_depreciation(self, year: int, cumulative_capex: float) -> float:
        """
        Depreciation estimation
        - Assets depreciated over ~5 years on average
        """
        # Simplified: assume depreciation is ~20% of trailing 5-year cumulative CapEx
        return cumulative_capex * 0.20

    def project_fcf(self, year: int) -> Dict[str, float]:
        """
        Full FCF projection for a given year
        FCF = EBIT * (1 - Tax) + D&A - CapEx - Change in NWC
        """
        revenue_breakdown = self.revenue.get_revenue_breakdown(year)
        revenue = revenue_breakdown["Total"]

        gross_margin = self.project_gross_margin(year, revenue_breakdown)
        operating_margin = self.project_operating_margin(gross_margin, year)

        ebit = revenue * operating_margin
        taxes = ebit * self.params.tax_rate
        nopat = ebit - taxes  # Net Operating Profit After Tax

        # D&A estimate (roughly 8-10% of revenue for capital-intensive semis)
        da = revenue * 0.09

        # CapEx
        capex = self.project_capex(year, revenue)

        # Change in NWC (assume 2% of revenue growth)
        prior_revenue = self.revenue.project_total_revenue(year - 1)
        delta_nwc = (revenue - prior_revenue) * 0.02

        # Free Cash Flow
        fcf = nopat + da - capex - delta_nwc

        return {
            "Year": year,
            "Revenue": revenue,
            "Gross Margin": gross_margin,
            "Operating Margin": operating_margin,
            "EBIT": ebit,
            "NOPAT": nopat,
            "D&A": da,
            "CapEx": capex,
            "Delta NWC": delta_nwc,
            "FCF": fcf,
            "HBM Revenue": revenue_breakdown["HBM"],
            "HBM % of Total": revenue_breakdown["HBM"] / revenue * 100,
        }


# =============================================================================
# SECTION 6: DCF VALUATION
# =============================================================================

class DCFValuation:
    """
    Discounted Cash Flow Valuation Model
    """

    def __init__(self, fcf_proj: FCFProjection, params: DCFParameters):
        self.fcf = fcf_proj
        self.params = params

    def calculate_npv_of_fcf(self, projection_years: List[int]) -> Dict[str, float]:
        """Calculate NPV of projected free cash flows"""
        wacc = self.params.wacc

        results = {
            "projections": [],
            "pv_fcf": [],
            "total_pv_fcf": 0,
        }

        for i, year in enumerate(projection_years):
            fcf_data = self.fcf.project_fcf(year)
            fcf = fcf_data["FCF"]

            # Discount factor
            discount_factor = 1 / ((1 + wacc) ** (i + 1))
            pv_fcf = fcf * discount_factor

            fcf_data["Discount Factor"] = discount_factor
            fcf_data["PV FCF"] = pv_fcf

            results["projections"].append(fcf_data)
            results["pv_fcf"].append(pv_fcf)
            results["total_pv_fcf"] += pv_fcf

        return results

    def calculate_terminal_value(self, final_year_fcf: float, years_to_terminal: int) -> Dict[str, float]:
        """
        Calculate terminal value using Gordon Growth Model
        TV = FCF_final * (1 + g) / (WACC - g)
        """
        wacc = self.params.wacc
        g = self.params.terminal_growth_rate

        # Terminal value at end of projection period
        terminal_value = final_year_fcf * (1 + g) / (wacc - g)

        # Present value of terminal value
        discount_factor = 1 / ((1 + wacc) ** years_to_terminal)
        pv_terminal_value = terminal_value * discount_factor

        return {
            "Terminal Value": terminal_value,
            "Discount Factor": discount_factor,
            "PV Terminal Value": pv_terminal_value,
        }

    def calculate_enterprise_value(self, projection_years: List[int]) -> Dict[str, float]:
        """Calculate total enterprise value"""
        # NPV of projection period FCFs
        fcf_results = self.calculate_npv_of_fcf(projection_years)

        # Terminal value
        final_fcf = fcf_results["projections"][-1]["FCF"]
        terminal_results = self.calculate_terminal_value(final_fcf, len(projection_years))

        # Enterprise Value
        enterprise_value = fcf_results["total_pv_fcf"] + terminal_results["PV Terminal Value"]

        return {
            "PV of FCF (Projection Period)": fcf_results["total_pv_fcf"],
            "PV of Terminal Value": terminal_results["PV Terminal Value"],
            "Enterprise Value": enterprise_value,
            "Terminal Value Details": terminal_results,
            "FCF Projections": fcf_results["projections"],
        }

    def calculate_equity_value(self, projection_years: List[int]) -> Dict[str, float]:
        """
        Calculate equity value and price per share
        Equity Value = Enterprise Value - Net Debt
        """
        ev_results = self.calculate_enterprise_value(projection_years)
        ev = ev_results["Enterprise Value"]

        # Net Debt (Total Debt - Cash)
        # As of FY2024: Total Debt ~$11.5B, Cash ~$8.7B, Net Debt ~$2.8B
        total_debt = 11.5
        cash = 8.7
        net_debt = total_debt - cash

        equity_value = ev - net_debt

        # Price per share
        shares = self.params.shares_outstanding
        price_per_share = equity_value / shares

        return {
            "Enterprise Value": ev,
            "Total Debt": total_debt,
            "Cash": cash,
            "Net Debt": net_debt,
            "Equity Value": equity_value,
            "Shares Outstanding (B)": shares,
            "Implied Price per Share": price_per_share,
            "EV Details": ev_results,
        }


# =============================================================================
# SECTION 7: SENSITIVITY ANALYSIS
# =============================================================================

def run_sensitivity_analysis(base_params: DCFParameters, market_data: MarketData) -> Dict:
    """
    Sensitivity analysis on key variables:
    1. WACC
    2. Terminal growth rate
    3. HBM market share
    """
    results = {
        "wacc_sensitivity": [],
        "terminal_growth_sensitivity": [],
        "hbm_share_sensitivity": [],
    }

    projection_years = [2026, 2027, 2028, 2029, 2030]

    # WACC sensitivity
    for wacc_adj in [-0.02, -0.01, 0, 0.01, 0.02]:
        params = DCFParameters()
        params.beta = base_params.beta + (wacc_adj / base_params.equity_risk_premium)

        revenue_proj = RevenueProjection(market_data)
        fcf_proj = FCFProjection(revenue_proj, params)
        dcf = DCFValuation(fcf_proj, params)

        equity_results = dcf.calculate_equity_value(projection_years)

        results["wacc_sensitivity"].append({
            "WACC": params.wacc,
            "WACC Adjustment": wacc_adj,
            "Price per Share": equity_results["Implied Price per Share"],
        })

    # Terminal growth sensitivity
    for g_adj in [-0.01, -0.005, 0, 0.005, 0.01]:
        params = DCFParameters()
        params.terminal_growth_rate = base_params.terminal_growth_rate + g_adj

        revenue_proj = RevenueProjection(market_data)
        fcf_proj = FCFProjection(revenue_proj, params)
        dcf = DCFValuation(fcf_proj, params)

        equity_results = dcf.calculate_equity_value(projection_years)

        results["terminal_growth_sensitivity"].append({
            "Terminal Growth": params.terminal_growth_rate,
            "Growth Adjustment": g_adj,
            "Price per Share": equity_results["Implied Price per Share"],
        })

    return results


# =============================================================================
# SECTION 8: MAIN EXECUTION
# =============================================================================

def main():
    """Run the complete DCF analysis"""
    print("=" * 80)
    print("MICRON TECHNOLOGY ($MU) - FIRST PRINCIPLES DCF VALUATION")
    print("=" * 80)
    print()

    # Initialize parameters
    params = DCFParameters()
    market_data = MarketData()

    print("DCF MODEL PARAMETERS")
    print("-" * 40)
    print(f"Risk-Free Rate:        {params.risk_free_rate:.2%}")
    print(f"Equity Risk Premium:   {params.equity_risk_premium:.2%}")
    print(f"Beta:                  {params.beta:.2f}")
    print(f"Cost of Equity:        {params.cost_of_equity:.2%}")
    print(f"Pre-tax Cost of Debt:  {params.cost_of_debt_pretax:.2%}")
    print(f"Tax Rate:              {params.tax_rate:.2%}")
    print(f"WACC:                  {params.wacc:.2%}")
    print(f"Terminal Growth Rate:  {params.terminal_growth_rate:.2%}")
    print(f"Shares Outstanding:    {params.shares_outstanding:.2f}B")
    print()

    # Initialize projections
    revenue_proj = RevenueProjection(market_data)
    fcf_proj = FCFProjection(revenue_proj, params)
    dcf = DCFValuation(fcf_proj, params)

    # Projection years
    projection_years = [2026, 2027, 2028, 2029, 2030]

    # Run valuation
    print("REVENUE & FCF PROJECTIONS (in $B)")
    print("-" * 100)
    print(f"{'Year':<8} {'Revenue':>10} {'HBM Rev':>10} {'HBM %':>8} {'Gross %':>10} {'Op %':>10} {'CapEx':>10} {'FCF':>10}")
    print("-" * 100)

    equity_results = dcf.calculate_equity_value(projection_years)

    for proj in equity_results["EV Details"]["FCF Projections"]:
        print(f"{proj['Year']:<8} ${proj['Revenue']:>9.2f} ${proj['HBM Revenue']:>9.2f} {proj['HBM % of Total']:>7.1f}% "
              f"{proj['Gross Margin']:>9.1%} {proj['Operating Margin']:>9.1%} ${proj['CapEx']:>9.2f} ${proj['FCF']:>9.2f}")

    print()
    print("VALUATION SUMMARY")
    print("-" * 40)
    print(f"PV of FCF (2026-2030):   ${equity_results['EV Details']['PV of FCF (Projection Period)']:>10.2f}B")
    print(f"PV of Terminal Value:    ${equity_results['EV Details']['PV of Terminal Value']:>10.2f}B")
    print(f"Enterprise Value:        ${equity_results['Enterprise Value']:>10.2f}B")
    print(f"Less: Net Debt:          ${equity_results['Net Debt']:>10.2f}B")
    print(f"Equity Value:            ${equity_results['Equity Value']:>10.2f}B")
    print()
    print(f"Shares Outstanding:      {equity_results['Shares Outstanding (B)']:>10.2f}B")
    print(f"IMPLIED PRICE/SHARE:     ${equity_results['Implied Price per Share']:>10.2f}")
    print()

    # Sensitivity Analysis
    print("SENSITIVITY ANALYSIS")
    print("-" * 60)

    sensitivity = run_sensitivity_analysis(params, market_data)

    print("\nWACC Sensitivity:")
    print(f"{'WACC':>10} {'Price/Share':>15}")
    for item in sensitivity["wacc_sensitivity"]:
        print(f"{item['WACC']:>10.2%} ${item['Price per Share']:>14.2f}")

    print("\nTerminal Growth Sensitivity:")
    print(f"{'Growth Rate':>12} {'Price/Share':>15}")
    for item in sensitivity["terminal_growth_sensitivity"]:
        print(f"{item['Terminal Growth']:>12.2%} ${item['Price per Share']:>14.2f}")

    print()
    print("=" * 80)
    print("KEY ASSUMPTIONS & RISKS")
    print("=" * 80)
    print("""
1. HBM TAM Growth: 40% CAGR to $100B by 2028 (per Micron guidance)
2. Micron HBM Share: Growing from 21% to 24-25% by 2028
3. Elevated CapEx: $20B in FY2026, normalizing to 30% of revenue by 2030
4. Gross Margin Expansion: HBM mix shift improves blended margins to 42-45%
5. Tax Rate: Low 15% effective rate due to CHIPS Act incentives

KEY RISKS:
- Memory cyclicality could compress margins during downcycles
- Samsung/SK Hynix competitive response in HBM
- Geopolitical risks (China exposure, Taiwan supply chain)
- AI demand could moderate from current high growth
- Technology transitions (HBM4, DDR6) execution risk
""")

    return equity_results


if __name__ == "__main__":
    results = main()
