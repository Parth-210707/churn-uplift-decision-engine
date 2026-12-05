from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def prepare_telco_data(cfg: dict) -> pd.DataFrame:
    raw_path = Path(cfg["data"]["telco_raw_path"])
    out_path = Path(cfg["data"]["telco_processed_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)

    # Fix known Telco issue: blank spaces in TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Drop ID column and encode target cleanly
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["Churn"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)

    df.to_parquet(out_path, index=False)
    print(f"[Telco] Saved {len(df):,} rows -> {out_path} | Churn rate: {df['Churn'].mean():.2%}")
    return df


def prepare_criteo_sample(cfg: dict, criteo_df: pd.DataFrame) -> pd.DataFrame:
    out_path = Path(cfg["data"]["criteo_processed_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sample_size = cfg["data"]["criteo_sample_size"]
    seed = cfg["project"]["random_seed"]

    # Stratify on both treatment and conversion so ratios stay realistic
    strat_key = criteo_df["treatment"].astype(str) + "_" + criteo_df["conversion"].astype(str)

    if len(criteo_df) > sample_size:
        sampled_df, _ = train_test_split(
            criteo_df,
            train_size=sample_size,
            random_state=seed,
            stratify=strat_key,
        )
    else:
        sampled_df = criteo_df.copy()

    sampled_df.to_parquet(out_path, index=False)
    print(
        f"[Criteo] Saved {len(sampled_df):,} rows -> {out_path} | "
        f"Treated: {sampled_df['treatment'].mean():.2%} | "
        f"Conversion: {sampled_df['conversion'].mean():.3%}"
    )
    return sampled_df


if __name__ == "__main__":
    config = load_config()
    if Path(config["data"]["telco_raw_path"]).exists():
        prepare_telco_data(config)
    else:
        print(f"Missing Telco CSV at {config['data']['telco_raw_path']}")