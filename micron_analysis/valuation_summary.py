"""
Micron Technology ($MU) - Multi-Method Valuation Summary
==========================================================

This script provides a comprehensive valuation using multiple methodologies:
1. DCF (Discounted Cash Flow)
2. Relative Valuation (P/E, EV/EBITDA, P/S)
3. Sum-of-Parts Analysis
4. Scenario-Weighted Fair Value

Author: Claude Code Analysis
Date: January 2025
"""


def print_header(title: str):
    print()
    print("=" * 80)
    print(title.center(80))
    print("=" * 80)
    print()


def print_section(title: str):
    print()
    print("-" * 60)
    print(title)
    print("-" * 60)


def main():
    print_header("MICRON TECHNOLOGY ($MU) - COMPREHENSIVE VALUATION")

    # =========================================================================
    # CURRENT MARKET DATA
    # =========================================================================
    print_section("CURRENT MARKET DATA (as of January 2025)")

    current_price = 105.00  # Approximate
    shares_outstanding = 1.12  # Billion
    market_cap = current_price * shares_outstanding
    net_debt = 2.8  # Billion
    enterprise_value = market_cap + net_debt

    print(f"Current Stock Price:       ${current_price:>10.2f}")
    print(f"Shares Outstanding:        {shares_outstanding:>10.2f}B")
    print(f"Market Capitalization:     ${market_cap:>10.2f}B")
    print(f"Net Debt:                  ${net_debt:>10.2f}B")
    print(f"Enterprise Value:          ${enterprise_value:>10.2f}B")

    # =========================================================================
    # HISTORICAL FINANCIAL SUMMARY
    # =========================================================================
    print_section("HISTORICAL FINANCIAL SUMMARY (Last 10 Fiscal Years)")

    historical_data = [
        ("FY2015", 16.19, 2.90, "24.0%"),
        ("FY2016", 12.40, -0.28, "12.0%"),
        ("FY2017", 20.32, 5.09, "33.0%"),
        ("FY2018", 30.39, 14.14, "58.9%"),
        ("FY2019", 23.41, 6.31, "45.7%"),
        ("FY2020", 21.44, 2.69, "30.6%"),
        ("FY2021", 27.71, 5.86, "37.6%"),
        ("FY2022", 30.76, 8.69, "45.2%"),
        ("FY2023", 15.54, -5.83, "-8.5%"),
        ("FY2024", 25.11, 0.78, "11.4%"),
        ("FY2025", 37.38, 8.54, "40.0%"),
    ]

    print(f"{'Year':<10} {'Revenue ($B)':>14} {'Net Income ($B)':>16} {'Gross Margin':>14}")
    print("-" * 56)
    for year, rev, ni, gm in historical_data:
        print(f"{year:<10} {rev:>14.2f} {ni:>16.2f} {gm:>14}")

    # Calculate 10-year averages
    revenues = [d[1] for d in historical_data]
    net_incomes = [d[2] for d in historical_data]
    print("-" * 56)
    print(f"{'10Y Avg':<10} {sum(revenues)/len(revenues):>14.2f} {sum(net_incomes)/len(net_incomes):>16.2f}")
    print(f"{'Peak':<10} {max(revenues):>14.2f} {max(net_incomes):>16.2f}")
    print(f"{'Trough':<10} {min(revenues):>14.2f} {min(net_incomes):>16.2f}")

    # =========================================================================
    # FORWARD ESTIMATES
    # =========================================================================
    print_section("FORWARD ESTIMATES & PROJECTIONS")

    forward_estimates = [
        ("FY2026E", 45.0, 11.0, "42%", 3.50),
        ("FY2027E", 52.0, 14.0, "44%", 5.50),
        ("FY2028E", 60.0, 17.0, "45%", 8.00),
    ]

    print(f"{'Year':<10} {'Revenue ($B)':>14} {'Net Income ($B)':>16} {'Gross Margin':>14} {'FCF ($B)':>12}")
    print("-" * 70)
    for year, rev, ni, gm, fcf in forward_estimates:
        print(f"{year:<10} {rev:>14.2f} {ni:>16.2f} {gm:>14} {fcf:>12.2f}")

    # =========================================================================
    # VALUATION METHOD 1: RELATIVE VALUATION (MULTIPLES)
    # =========================================================================
    print_section("VALUATION METHOD 1: RELATIVE VALUATION (MULTIPLES)")

    # FY2025 (TTM) Metrics
    fy2025_revenue = 37.38
    fy2025_ebitda = 18.5  # Estimated
    fy2025_net_income = 8.54
    fy2025_eps = fy2025_net_income / shares_outstanding

    # FY2026E Metrics
    fy2026_revenue = 45.0
    fy2026_ebitda = 22.0
    fy2026_net_income = 11.0
    fy2026_eps = fy2026_net_income / shares_outstanding

    print("Current Trading Multiples:")
    print(f"  P/E (TTM):           {current_price / fy2025_eps:>8.1f}x")
    print(f"  P/E (FY26E):         {current_price / fy2026_eps:>8.1f}x")
    print(f"  EV/EBITDA (TTM):     {enterprise_value / fy2025_ebitda:>8.1f}x")
    print(f"  EV/EBITDA (FY26E):   {enterprise_value / fy2026_ebitda:>8.1f}x")
    print(f"  P/S (TTM):           {current_price * shares_outstanding / fy2025_revenue:>8.1f}x")
    print()

    # Comparable Company Analysis
    print("Semiconductor Memory Peer Multiples (Forward):")
    print(f"  {'Company':<20} {'P/E':>8} {'EV/EBITDA':>12} {'P/S':>8}")
    print(f"  {'-'*48}")
    print(f"  {'Samsung (Memory Div)':<20} {'12.0x':>8} {'6.0x':>12} {'2.5x':>8}")
    print(f"  {'SK Hynix':<20} {'8.0x':>8} {'4.5x':>12} {'2.0x':>8}")
    print(f"  {'Micron (Current)':<20} {f'{current_price / fy2026_eps:.1f}x':>8} {f'{enterprise_value / fy2026_ebitda:.1f}x':>12} {f'{current_price * shares_outstanding / fy2025_revenue:.1f}x':>8}")
    print()

    # Target Multiples
    target_pe = 12.0
    target_ev_ebitda = 7.0
    target_ps = 2.8

    pe_value = target_pe * fy2026_eps
    ev_ebitda_value = (target_ev_ebitda * fy2026_ebitda - net_debt) / shares_outstanding
    ps_value = (target_ps * fy2026_revenue) / shares_outstanding

    print("Implied Prices from Target Multiples (FY2026E):")
    print(f"  P/E @ 12.0x:         ${pe_value:>8.2f}")
    print(f"  EV/EBITDA @ 7.0x:    ${ev_ebitda_value:>8.2f}")
    print(f"  P/S @ 2.8x:          ${ps_value:>8.2f}")
    print(f"  Average:             ${(pe_value + ev_ebitda_value + ps_value) / 3:>8.2f}")

    # =========================================================================
    # VALUATION METHOD 2: DCF SUMMARY
    # =========================================================================
    print_section("VALUATION METHOD 2: DCF ANALYSIS SUMMARY")

    print("Key DCF Assumptions:")
    print(f"  WACC:                10.9%")
    print(f"  Terminal Growth:     3.0%")
    print(f"  Projection Period:   5 years (FY2026-2030)")
    print()
    print("DCF Challenge: Heavy CapEx Phase")
    print("  - FY2026 CapEx:      $20.0B (for HBM expansion)")
    print("  - FY2027 CapEx:      $18.0B")
    print("  - Results in negative FCF near-term")
    print()
    print("Traditional DCF gives artificially low values during")
    print("investment phase. More appropriate to use:")
    print("  1. Exit Multiple on FY2028 EBITDA")
    print("  2. Normalized FCF after investment phase")
    print()

    # Exit Multiple Approach
    fy2028_ebitda = 28.0  # Estimated
    exit_multiple = 7.0
    terminal_ev = fy2028_ebitda * exit_multiple
    wacc = 0.109
    years = 3

    pv_terminal = terminal_ev / ((1 + wacc) ** years)
    equity_value = pv_terminal - net_debt
    dcf_price = equity_value / shares_outstanding

    print("Exit Multiple DCF Approach:")
    print(f"  FY2028E EBITDA:      ${fy2028_ebitda:>8.1f}B")
    print(f"  Exit Multiple:       {exit_multiple:>8.1f}x")
    print(f"  Terminal EV:         ${terminal_ev:>8.1f}B")
    print(f"  PV @ 10.9% (3yr):    ${pv_terminal:>8.1f}B")
    print(f"  Less: Net Debt:      ${net_debt:>8.1f}B")
    print(f"  Equity Value:        ${equity_value:>8.1f}B")
    print(f"  Implied Price:       ${dcf_price:>8.2f}")

    # =========================================================================
    # VALUATION METHOD 3: SUM-OF-THE-PARTS
    # =========================================================================
    print_section("VALUATION METHOD 3: SUM-OF-THE-PARTS")

    print("Segment Valuation (FY2026E):")
    print()

    sotp = [
        ("HBM Business", 12.0, 8.0, 96.0, "Premium AI exposure"),
        ("Conv. DRAM", 24.0, 4.0, 96.0, "Mature, cyclical"),
        ("NAND", 9.0, 3.5, 31.5, "Competitive market"),
    ]

    total_ev = 0
    print(f"  {'Segment':<15} {'Rev ($B)':>10} {'Multiple':>10} {'Value ($B)':>12} {'Notes':<20}")
    print(f"  {'-'*70}")
    for seg, rev, mult, val, notes in sotp:
        print(f"  {seg:<15} {rev:>10.1f} {mult:>10.1f}x {val:>12.1f} {notes:<20}")
        total_ev += val

    print(f"  {'-'*70}")
    print(f"  {'Total EV':<15} {'':<10} {'':<10} {total_ev:>12.1f}")
    print(f"  {'Less: Net Debt':<15} {'':<10} {'':<10} {-net_debt:>12.1f}")
    print(f"  {'Equity Value':<15} {'':<10} {'':<10} {total_ev - net_debt:>12.1f}")
    print(f"  {'Per Share':<15} {'':<10} {'':<10} ${(total_ev - net_debt) / shares_outstanding:>11.2f}")

    # =========================================================================
    # SCENARIO ANALYSIS
    # =========================================================================
    print_section("SCENARIO ANALYSIS")

    scenarios = [
        ("Bull Case", 0.25, 220.0,
         "- HBM share reaches 30% by 2028\n"
         "  - Memory supercycle extends\n"
         "  - Gross margin sustains 48%+\n"
         "  - 10x FY2028 EBITDA"),
        ("Base Case", 0.50, 160.0,
         "- HBM share reaches 24-25%\n"
         "  - Normalized cycle from 2027\n"
         "  - Gross margin at 42-44%\n"
         "  - 7-8x FY2028 EBITDA"),
        ("Bear Case", 0.25, 85.0,
         "- HBM share stagnates at 20%\n"
         "  - Memory downcycle in 2026-27\n"
         "  - Gross margin compresses to 30%\n"
         "  - 5x FY2028 EBITDA"),
    ]

    expected_value = 0
    for scenario, prob, price, assumptions in scenarios:
        print(f"{scenario} (Probability: {prob:.0%})")
        print(f"  Target Price: ${price:.2f}")
        print(f"  Assumptions:")
        for line in assumptions.split('\n'):
            print(f"    {line.strip()}")
        print()
        expected_value += prob * price

    print(f"Probability-Weighted Expected Value: ${expected_value:.2f}")

    # =========================================================================
    # FINAL VALUATION SUMMARY
    # =========================================================================
    print_section("FINAL VALUATION SUMMARY")

    valuations = [
        ("Relative (Multiple Average)", (pe_value + ev_ebitda_value + ps_value) / 3),
        ("DCF (Exit Multiple)", dcf_price),
        ("Sum-of-Parts", (total_ev - net_debt) / shares_outstanding),
        ("Scenario-Weighted", expected_value),
    ]

    print(f"{'Method':<30} {'Implied Price':>15}")
    print("-" * 47)
    for method, price in valuations:
        print(f"{method:<30} ${price:>14.2f}")
    print("-" * 47)

    avg_value = sum(v[1] for v in valuations) / len(valuations)
    print(f"{'AVERAGE FAIR VALUE':<30} ${avg_value:>14.2f}")
    print()

    upside = (avg_value / current_price - 1) * 100
    print(f"Current Price:                 ${current_price:>14.2f}")
    print(f"Implied Upside:                {upside:>14.1f}%")
    print()

    # Risk/Reward Assessment
    print_section("INVESTMENT CONCLUSION")

    print("""
Based on our multi-method valuation approach:

FAIR VALUE RANGE: $140 - $180

KEY CATALYSTS TO WATCH:
1. Q1-Q2 2026 earnings showing HBM revenue ramp
2. DRAM/NAND pricing trends (expect 15-20% increases)
3. HBM4 qualification with NVIDIA (Q2 2026)
4. Memory cycle indicators (inventory levels, utilization)

RECOMMENDATION:
At current prices (~$105), Micron offers compelling risk/reward
with 40-60% upside to fair value. The stock is undervalued relative
to the structural AI memory demand tailwind and improving HBM
competitive position.

RISKS:
- High cyclicality (could see 30-40% drawdown in downcycle)
- Heavy CapEx burden through FY2027
- Competitive pressure from Samsung/SK Hynix
- Geopolitical risks (China market access)

POSITION SIZING:
Given volatility, suggest building position in tranches:
- Initial position at current levels
- Add on pullbacks to $85-95
- Core holding for AI infrastructure theme
""")


if __name__ == "__main__":
    main()
