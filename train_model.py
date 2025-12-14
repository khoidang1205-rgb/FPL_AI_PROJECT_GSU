import time
import requests
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# pip install xgboost
from xgboost import XGBRegressor


BASE = "https://fantasy.premierleague.com/api"


# -------------------------------------------------
# 1. API helpers (added timeout + retry)
# -------------------------------------------------
def fetch_bootstrap(timeout: int = 20):
    resp = requests.get(f"{BASE}/bootstrap-static/", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_player_history(player_id: int, retries: int = 3, timeout: int = 20, sleep: float = 0.15) -> pd.DataFrame:
    url = f"{BASE}/element-summary/{player_id}/"

    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if sleep:
                time.sleep(sleep)  # be nice to the API
            return pd.DataFrame(data.get("history", []))

        except requests.exceptions.ReadTimeout:
            print(f"  ReadTimeout for player {player_id} (attempt {attempt+1}/{retries})")
            if attempt == retries - 1:
                print(f"  -> skipping player {player_id}")
                return pd.DataFrame()
            time.sleep(1)

        except requests.exceptions.RequestException as e:
            print(f"  Request error for player {player_id}: {e} -> skipping")
            return pd.DataFrame()

    return pd.DataFrame()


# -------------------------------------------------
# 2. Build full match-level dataset with features
# -------------------------------------------------
def build_full_dataset(min_minutes: int = 1, top_n: int | None = None):
    boot = fetch_bootstrap()

    players = pd.DataFrame(boot["elements"])
    teams = pd.DataFrame(boot["teams"])[
        ["id", "name", "strength_overall_home", "strength_overall_away"]
    ]
    teams = teams.rename(
        columns={
            "id": "team_id",
            "name": "team_name",
        }
    )

    # Optional speedup: only use top N players by total_points
    if top_n is not None:
        players = players.sort_values("total_points", ascending=False).head(top_n).reset_index(drop=True)
        print(f"Using top {top_n} players by total_points")

    all_rows = []

    print(f"Total players being processed: {len(players)}")
    for idx, p in players.iterrows():
        pid = int(p["id"])
        name = f"{p['first_name']} {p['second_name']}".strip()

        hist = fetch_player_history(pid)
        if hist.empty:
            continue

        hist["player_id"] = pid
        hist["player_name"] = name
        all_rows.append(hist)

        if (idx + 1) % 50 == 0:
            print(f"  processed {idx+1} players...")

    if not all_rows:
        raise RuntimeError("No match history was collected. Check internet / API access.")

    df = pd.concat(all_rows, ignore_index=True)

    # 3. Basic cleaning
    df = df.rename(columns={"round": "gw"})
    df = df[df["minutes"] >= min_minutes].copy()

    # 4. Map opponent strength
    opp = teams.add_prefix("opp_")
    df = df.merge(
        opp,
        left_on="opponent_team",
        right_on="opp_team_id",
        how="left",
    )

    df["was_home"] = df["was_home"].astype(int)

    df["opp_strength"] = np.where(
        df["was_home"] == 1,
        df["opp_strength_overall_away"],
        df["opp_strength_overall_home"],
    )

    # 5. Rolling form features (past games only)
    df = df.sort_values(["player_id", "gw"]).copy()
    group = df.groupby("player_id")

    df["roll3_points"] = group["total_points"].shift(1).rolling(3).mean()
    df["roll5_points"] = group["total_points"].shift(1).rolling(5).mean()
    df["roll3_minutes"] = group["minutes"].shift(1).rolling(3).mean()
    df["roll5_minutes"] = group["minutes"].shift(1).rolling(5).mean()
    df["roll3_goals"] = group["goals_scored"].shift(1).rolling(3).mean()
    df["roll3_assists"] = group["assists"].shift(1).rolling(3).mean()

    roll_cols = [c for c in df.columns if c.startswith("roll")]
    df[roll_cols] = df[roll_cols].fillna(0.0)

    # 6. Final feature list + target
    feature_cols = [
        "minutes",
        "was_home",
        "bps",
        "ict_index",
        "value",
        "influence",
        "creativity",
        "threat",
        "opp_strength",
        "roll3_points",
        "roll5_points",
        "roll3_minutes",
        "roll5_minutes",
        "roll3_goals",
        "roll3_assists",
    ]

    target = "total_points"  # correct name

    df = df.dropna(subset=feature_cols + [target])

    return df, feature_cols, target


# -------------------------------------------------
# 3. Train baseline + Linear + Ridge + XGBoost
# -------------------------------------------------
def train_models(test_size: float = 0.2, top_n: int | None = None):
    df, feature_cols, target = build_full_dataset(min_minutes=1, top_n=top_n)

    print(f"Final dataset size: {len(df)} rows")

    X = df[feature_cols].astype(float).values
    y = df[target].astype(float).values

    # Baseline = 5-game rolling mean points (already computed)
    baseline = df["roll5_points"].astype(float).values

    # Split everything consistently
    X_train, X_test, y_train, y_test, base_train, base_test = train_test_split(
        X, y, baseline, test_size=test_size, shuffle=True, random_state=42
    )

    def metrics(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = mse ** 0.5
        return mae, rmse

    results = {}

    # ---- Baseline
    results["Baseline_roll5"] = metrics(y_test, base_test)

    # ---- Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    results["Linear"] = metrics(y_test, lr_pred)

    # ---- Ridge Regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    results["Ridge"] = metrics(y_test, ridge_pred)

    # ---- XGBoost Regression
    xgb = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=42,
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    results["XGBoost"] = metrics(y_test, xgb_pred)

    # Print table
    print("\nModel comparison (lower is better):")
    print("{:<16} {:>10} {:>10}".format("Model", "MAE", "RMSE"))
    print("-" * 40)
    for name, (mae, rmse) in results.items():
        print("{:<16} {:>10.4f} {:>10.4f}".format(name, mae, rmse))

    # Save dataset for paper
    df.to_csv("fpl_dataset_with_features.csv", index=False)
    print("\nSaved dataset to fpl_dataset_with_features.csv")

    return results


if __name__ == "__main__":
    # top_n=None means all players (slow, can timeout).
    # For speed/reliability, set top_n=200 or 300.
    train_models(test_size=0.2, top_n=None)
