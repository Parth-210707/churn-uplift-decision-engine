from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def simulate_policy(
    df: pd.DataFrame,
    score_col: str | None,
    budget: float = 10000.0,
    offer_cost: float = 0.50,
    value_per_visit: float = 40.0,
    apply_profit_threshold: bool = True,
    seed: int = 42,
) -> dict:
    """Evaluate realized incremental visits, net profit, and ROI under a fixed campaign budget."""
    max_users = min(int(budget // offer_cost), len(df))

    if score_col is None:
        selected = df.sample(n=max_users, random_state=seed)
    else:
        ranked = df.sort_values(by=score_col, ascending=False)
        if apply_profit_threshold:
            min_profitable_uplift = offer_cost / value_per_visit
            ranked = ranked[ranked[score_col] >= min_profitable_uplift]
        selected = ranked.head(max_users)

    n_targeted = len(selected)
    if n_targeted == 0:
        return {"targeted_users": 0, "spend": 0.0, "observed_uplift": 0.0, "inc_visits": 0.0, "net_profit": 0.0, "roi_pct": 0.0}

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

    policies = [
        ("Random Targeting", None, False),
        ("Response-Propensity", "propensity_prob", False),
        ("S-Learner Uplift", "s_uplift", True),
        ("T-Learner Uplift", "t_uplift", True),
        ("X-Learner Uplift", "x_uplift", True),
    ]

    rows = {
        name: simulate_policy(
            df, col, budget=budget, offer_cost=offer_cost,
            value_per_visit=value_per_visit, apply_profit_threshold=use_thresh
        )
        for name, col, use_thresh in policies
    }
    summary = pd.DataFrame(rows).T
    print(f"\n=== Module 3: Campaign ROI Simulation (Budget: USD {budget:,.0f}, Cost: USD {offer_cost:.2f}/user, Assumed Value: USD {value_per_visit:.0f}/visit) ===")
    print(summary.to_string())

    Path("models").mkdir(exist_ok=True)
    colors = ["#9ca3af", "#475569", "#2563eb", "#ea580c", "#16a34a"]
    plt.figure(figsize=(9, 4.8))
    bars = plt.bar(summary.index, summary["net_profit"], color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("Net Profit (USD)")
    plt.title(f"Net Profit Comparison Under USD {budget:,.0f} Budget (Assumed USD {value_per_visit:.0f}/Visit)")
    plt.xticks(rotation=12)
    for bar, val in zip(bars, summary["net_profit"]):
        label = f"-${abs(val):,.0f}" if val < 0 else f"${val:,.0f}"
        va = "bottom" if val >= 0 else "top"
        plt.text(bar.get_x() + bar.get_width() / 2, val, label, ha="center", va=va, fontweight="bold", fontsize=9)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/roi_comparison.png", dpi=150)
    plt.close()
    print("\nSaved models/roi_comparison.png")
    return summary


if __name__ == "__main__":
    run_roi_comparison()