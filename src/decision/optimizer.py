from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def simulate_policy(
    df: pd.DataFrame,
    score_col: str | None,
    budget: float = 10000.0,
    offer_cost: float = 0.50,
    value_per_visit: float = 40.0,
    seed: int = 42,
) -> dict:
    """Evaluate realized incremental visits, net profit, and ROI under a fixed budget."""
    max_users = min(int(budget // offer_cost), len(df))

    if score_col is None:
        # Random targeting baseline
        selected = df.sample(n=max_users, random_state=seed)
    else:
        # Target highest predicted uplift users whose expected profit > 0
        min_profitable_uplift = offer_cost / value_per_visit
        ranked = df.sort_values(by=score_col, ascending=False)
        profitable = ranked[ranked[score_col] >= min_profitable_uplift]
        selected = profitable.head(max_users)

    n_targeted = len(selected)
    if n_targeted == 0:
        return {"targeted_users": 0, "spend": 0.0, "inc_visits": 0.0, "net_profit": 0.0, "roi_pct": 0.0}

    treated_rate = selected.loc[selected["treatment"] == 1, "visit"].mean()
    control_rate = selected.loc[selected["treatment"] == 0, "visit"].mean()
    observed_uplift = float(treated_rate - control_rate)

    inc_visits = n_targeted * observed_uplift
    spend = n_targeted * offer_cost
    gross_value = inc_visits * value_per_visit
    net_profit = gross_value - spend
    roi_pct = (net_profit / spend) * 100 if spend > 0 else 0.0

    return {
        "targeted_users": n_targeted,
        "spend": round(spend, 2),
        "observed_uplift": round(observed_uplift, 4),
        "inc_visits": round(inc_visits, 1),
        "net_profit": round(net_profit, 2),
        "roi_pct": round(roi_pct, 1),
    }


def run_roi_comparison(
    preds_path: str = "models/uplift_test_preds.parquet",
    budget: float = 10000.0,
    offer_cost: float = 0.50,
    value_per_visit: float = 40.0,
) -> pd.DataFrame:
    df = pd.read_parquet(preds_path)

    policies = {
        "Random Targeting": None,
        "S-Learner Uplift": "s_uplift",
        "T-Learner Uplift": "t_uplift",
        "X-Learner Uplift": "x_uplift",
    }

    rows = {
        name: simulate_policy(df, col, budget=budget, offer_cost=offer_cost, value_per_visit=value_per_visit)
        for name, col in policies.items()
    }
    summary = pd.DataFrame(rows).T
    print(f"\n=== Module 3: Retention ROI Simulation (Budget: ${budget:,.0f}, Cost: ${offer_cost:.2f}/user, Value: ${value_per_visit:.0f}/visit) ===")
    print(summary.to_string())

    # Save ROI comparison chart
    Path("models").mkdir(exist_ok=True)
    colors = ["#9ca3af", "#2563eb", "#ea580c", "#16a34a"]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(summary.index, summary["net_profit"], color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("Net Profit ($)")
    plt.title(f"Net Profit Comparison Under ${budget:,.0f} Campaign Budget")
    for bar, val in zip(bars, summary["net_profit"]):
        offset = 600 if val >= 0 else -1400
        plt.text(bar.get_x() + bar.get_width() / 2, val + offset, f"${val:,.0f}", ha="center", fontweight="bold")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/roi_comparison.png", dpi=150)
    plt.close()
    print("\nSaved models/roi_comparison.png")
    return summary


if __name__ == "__main__":
    run_roi_comparison()