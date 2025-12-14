import requests
import pandas as pd


def load_fpl_data(url: str = "https://fantasy.premierleague.com/api/bootstrap-static/") -> pd.DataFrame:
    """
    Fetch FPL bootstrap-static JSON, filter to useful columns,
    convert types, and return a clean players DataFrame.
    """
    # --- 1. Get JSON from the API ---
    data = requests.get(url).json()

    # --- 2. Turn players ("elements") into a DataFrame ---
    players_raw = pd.DataFrame(data["elements"])

    # --- 3. Keep only the columns we care about ---
    use_cols = [
        "id",
        "web_name",
        "team",
        "element_type",
        "now_cost",
        "selected_by_percent",
        "form",
        "points_per_game",
        "total_points",
        "minutes",
        "goals_scored",
        "assists",
        "clean_sheets",
        "goals_conceded",
        "expected_goals",
        "expected_assists",
        "expected_goal_involvements",
        "expected_goals_conceded",
    ]

    players = players_raw[use_cols].copy()

    # --- 4. Convert numeric-looking columns to real numbers ---
    numeric_cols = [
        "now_cost",
        "selected_by_percent",
        "form",
        "points_per_game",
        "total_points",
        "minutes",
        "goals_scored",
        "assists",
        "clean_sheets",
        "goals_conceded",
        "expected_goals",
        "expected_assists",
        "expected_goal_involvements",
        "expected_goals_conceded",
    ]

    for col in numeric_cols:
        players[col] = pd.to_numeric(players[col], errors="coerce")

    # cost comes as tenths of a million (e.g. 75 = 7.5m)
    players["now_cost"] = players["now_cost"] / 10.0

    return players


# Run this file directly to test it
if __name__ == "__main__":
    df = load_fpl_data()
    print(df.head())          # show first 5 players
    print("\nShape:", df.shape)  # (rows, columns)
