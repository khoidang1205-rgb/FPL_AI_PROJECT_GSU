import os
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from xgboost import XGBRegressor

# ------------------------------------------------------
# Config
# ------------------------------------------------------
BASE = "https://fantasy.premierleague.com/api"
CSV_PATH = "fpl_dataset_with_features.csv"  # produced by train_model.py
CACHE_DIR = ".fpl_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

FEATURE_COLS = [
    "minutes", "was_home", "bps", "ict_index", "value",
    "influence", "creativity", "threat", "opp_strength",
    "roll3_points", "roll5_points", "roll3_minutes", "roll5_minutes",
    "roll3_goals", "roll3_assists",
]
TARGET_COL = "total_points"

# MAE/RMSE numbers from your experiment (for display)
MODEL_METRICS = [
    ("Baseline (roll5)", 2.4771, 3.5225),
    ("Linear",           0.8352, 1.1549),
    ("Ridge",            0.8353, 1.1550),
    ("XGBoost",          0.6652, 1.0300),
]

# ------------------------------------------------------
# Flask app + global caches
# ------------------------------------------------------
app = Flask(__name__)

_bootstrap_cache: Dict[str, Any] = {"t": 0.0, "data": None}
_model: Optional[XGBRegressor] = None
_teams_df: Optional[pd.DataFrame] = None
_players_meta: Optional[List[Dict[str, Any]]] = None


# ------------------------------------------------------
# HTTP helpers (timeout + retry)
# ------------------------------------------------------
def get_json(url: str, timeout: int = 20, retries: int = 3, sleep: float = 0.1) -> Any:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            r = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            r.raise_for_status()
            if sleep:
                time.sleep(sleep)
            return r.json()
        except requests.exceptions.RequestException as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(0.6)
            else:
                raise
    raise last_err  # type: ignore[misc]


def disk_cached_json(cache_key: str, url: str) -> Any:
    path = os.path.join(CACHE_DIR, cache_key)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    data = get_json(url)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass
    return data


# ------------------------------------------------------
# FPL API helpers
# ------------------------------------------------------
def fetch_bootstrap(ttl_seconds: int = 300) -> Dict[str, Any]:
    now = time.time()
    if _bootstrap_cache["data"] is not None and (now - _bootstrap_cache["t"]) < ttl_seconds:
        return _bootstrap_cache["data"]  # type: ignore[return-value]
    data = get_json(f"{BASE}/bootstrap-static/")
    _bootstrap_cache["data"] = data
    _bootstrap_cache["t"] = now
    return data  # type: ignore[return-value]


def fetch_element_summary(element_id: int) -> Dict[str, Any]:
    return disk_cached_json(
        f"element_{element_id}.json",
        f"{BASE}/element-summary/{element_id}/",
    )


def get_future_gws(bootstrap: Dict[str, Any], horizon: int) -> List[int]:
    events = sorted(bootstrap["events"], key=lambda e: e["id"])
    idx = None
    for i, ev in enumerate(events):
        if ev.get("is_next"):
            idx = i
            break
    if idx is None:
        for i, ev in enumerate(events):
            if ev.get("is_current"):
                idx = i
                break
    if idx is None:
        idx = 0
    slice_events = events[idx: idx + horizon]
    return [int(e["id"]) for e in slice_events]


# ------------------------------------------------------
# Model loading
# ------------------------------------------------------
def load_model_from_csv() -> XGBRegressor:
    df = pd.read_csv(CSV_PATH)
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    X = df[FEATURE_COLS].astype(float).values
    y = df[TARGET_COL].astype(float).values

    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X, y)
    return model


# ------------------------------------------------------
# Feature engineering + prediction
# ------------------------------------------------------
def last_n_mean(history_df: pd.DataFrame, col: str, n: int) -> float:
    if history_df.empty or col not in history_df.columns:
        return 0.0
    vals = pd.to_numeric(history_df[col], errors="coerce").dropna().to_numpy()
    if len(vals) == 0:
        return 0.0
    return float(np.mean(vals[-n:]))


def build_feature_vector(
    history_df: pd.DataFrame,
    was_home: int,
    opp_strength: float,
    now_cost: float,
) -> np.ndarray:
    roll3_points = last_n_mean(history_df, "total_points", 3)
    roll5_points = last_n_mean(history_df, "total_points", 5)
    roll3_minutes = last_n_mean(history_df, "minutes", 3)
    roll5_minutes = last_n_mean(history_df, "minutes", 5)
    roll3_goals = last_n_mean(history_df, "goals_scored", 3)
    roll3_assists = last_n_mean(history_df, "assists", 3)

    bps = last_n_mean(history_df, "bps", 3)
    ict_index = last_n_mean(history_df, "ict_index", 3)
    influence = last_n_mean(history_df, "influence", 3)
    creativity = last_n_mean(history_df, "creativity", 3)
    threat = last_n_mean(history_df, "threat", 3)

    minutes = roll5_minutes

    row = {
        "minutes": minutes,
        "was_home": float(was_home),
        "bps": bps,
        "ict_index": ict_index,
        "value": float(now_cost),
        "influence": influence,
        "creativity": creativity,
        "threat": threat,
        "opp_strength": float(opp_strength),
        "roll3_points": roll3_points,
        "roll5_points": roll5_points,
        "roll3_minutes": roll3_minutes,
        "roll5_minutes": roll5_minutes,
        "roll3_goals": roll3_goals,
        "roll3_assists": roll3_assists,
    }

    return np.array([row[c] for c in FEATURE_COLS], dtype=float)


def blend_prediction(raw_pred: float, baseline: float, max_delta: float = 1.5) -> float:
    """
    Conservative: baseline = roll5_points, limit model movement around baseline.
    Then clamp to [0, 25] to avoid crazy outliers.
    """
    if baseline <= 0:
        baseline = raw_pred

    diff = raw_pred - baseline
    if diff > max_delta:
        diff = max_delta
    elif diff < -max_delta:
        diff = -max_delta

    blended = baseline + diff
    blended = max(0.0, min(25.0, blended))
    return float(blended)


def _predict_single_gw(
    model: XGBRegressor,
    summ: Dict[str, Any],
    history_df: pd.DataFrame,
    element_row: Dict[str, Any],
    teams_df: pd.DataFrame,
    gw_id: int,
) -> Optional[float]:
    fixtures = [f for f in summ.get("fixtures", []) if f.get("event") == gw_id]
    if not fixtures:
        return None

    now_cost = float(element_row.get("now_cost", 0))
    preds: List[float] = []

    for fx in fixtures:
        is_home = bool(fx.get("is_home"))
        was_home = 1 if is_home else 0

        if is_home:
            opp_id = int(fx["team_a"])
            opp_strength = float(
                teams_df.loc[teams_df["team_id"] == opp_id, "strength_overall_away"].iloc[0]
            )
        else:
            opp_id = int(fx["team_h"])
            opp_strength = float(
                teams_df.loc[teams_df["team_id"] == opp_id, "strength_overall_home"].iloc[0]
            )

        x = build_feature_vector(history_df, was_home, opp_strength, now_cost)
        raw = float(model.predict(x.reshape(1, -1))[0])
        preds.append(raw)

    return float(np.sum(preds))


def predict_player_gws(
    model: XGBRegressor,
    element_id: int,
    element_row: Dict[str, Any],
    gw_ids: List[int],
    teams_df: pd.DataFrame,
    pre_summ: Optional[Dict[str, Any]] = None,
    pre_hist: Optional[pd.DataFrame] = None,
) -> Tuple[List[Dict[str, Any]], float, float, float]:
    """
    Return:
      rows:   [{gw, raw, pred}, ...]
      baseline_roll5
      total_raw
      total_blended
    """
    summ = pre_summ or fetch_element_summary(element_id)
    history_df = pre_hist if pre_hist is not None else pd.DataFrame(summ.get("history", []))

    baseline = last_n_mean(history_df, "total_points", 5)

    rows: List[Dict[str, Any]] = []
    total_raw = 0.0
    total_blended = 0.0

    for gw in gw_ids:
        raw = _predict_single_gw(model, summ, history_df, element_row, teams_df, gw)
        if raw is None:
            rows.append({"gw": gw, "raw": None, "pred": None})
            continue

        total_raw += raw
        blended = blend_prediction(raw, baseline)
        total_blended += blended

        rows.append(
            {
                "gw": gw,
                "raw": round(raw, 2),
                "pred": round(blended, 2),
            }
        )

    return rows, baseline, total_raw, total_blended


# ------------------------------------------------------
# Routes – HTML (single-page app)
# ------------------------------------------------------
@app.get("/")
def home() -> str:
    metrics_rows = "".join(
        f"<tr><td>{name}</td><td>{mae:.4f}</td><td>{rmse:.4f}</td></tr>"
        for (name, mae, rmse) in MODEL_METRICS
    )

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>FPL AI – Player Point Predictor</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body {{
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 0;
      padding: 0;
      background: #0f172a;
      color: #111827;
    }}
    .page {{
      max-width: 1100px;
      margin: 0 auto;
      padding: 24px 16px 40px;
    }}
    h1 {{
      margin-bottom: 4px;
      color: #e5e7eb;
    }}
    h2 {{
      margin: 0 0 8px 0;
      color: #111827;
    }}
    .subtitle {{
      color: #9ca3af;
      margin-bottom: 16px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: minmax(0, 2fr) minmax(0, 1fr);
      gap: 16px;
      margin-bottom: 16px;
    }}
    .card {{
      background: #f9fafb;
      border-radius: 12px;
      padding: 18px 20px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.24);
    }}
    .card-dark {{
      background: #020617;
      border-radius: 12px;
      padding: 18px 20px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.35);
      color: #e5e7eb;
      margin-bottom: 18px;
    }}
    label {{
      display: inline-block;
      margin-right: 6px;
      font-size: 14px;
    }}
    select, input, button {{
      padding: 6px 10px;
      font-size: 14px;
    }}
    select, input {{
      border-radius: 6px;
      border: 1px solid #d1d5db;
      background: #fff;
    }}
    button {{
      cursor: pointer;
      border-radius: 6px;
      border: 1px solid #2563eb;
      background: #2563eb;
      color: #fff;
      font-weight: 500;
      padding: 6px 14px;
    }}
    button:hover {{
      background: #1d4ed8;
    }}
    table {{
      border-collapse: collapse;
      width: 100%;
      margin-top: 14px;
      font-size: 14px;
    }}
    th, td {{
      border: 1px solid #e5e7eb;
      padding: 7px 8px;
      text-align: left;
    }}
    th {{
      background: #f3f4f6;
      font-weight: 600;
    }}
    .muted {{
      color: #6b7280;
      margin-top: 8px;
      font-size: 13px;
    }}
    .error {{
      color: #b91c1c;
      margin-top: 8px;
      font-size: 13px;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      padding: 3px 8px;
      border-radius: 999px;
      background: #e5e7eb;
      font-size: 12px;
      margin-right: 6px;
    }}
    .pill.good {{
      background: #dcfce7;
      color: #166534;
    }}
    .field-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-top: 4px;
      margin-bottom: 6px;
    }}
    #pointsChart {{
      margin-top: 10px;
    }}
    .metrics-table td:first-child {{
      font-weight: 500;
    }}
    @media (max-width: 900px) {{
      .grid {{
        grid-template-columns: minmax(0, 1fr);
      }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <div class="card-dark">
      <h1>FPL AI – Player Point Predictor</h1>
      <div class="subtitle">
        Trained on historic FPL match data with rolling form + opponent strength.
        Below you can inspect predictions for a single player and see the top projected picks for the next few gameweeks.
      </div>
      <div>
        <span class="pill good">XGBoost MAE ≈ 0.67</span>
        <span class="pill good">XGBoost RMSE ≈ 1.03</span>
        <span class="pill">Baseline: roll5_points</span>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <h2>1. Single Player Prediction</h2>
        <p class="muted">
          Choose a player, set how many upcoming gameweeks to predict, then click
          <strong>Predict</strong>. Predictions are a blend of the XGBoost model
          and a simple 5-match average baseline to keep things realistic.
        </p>

        <div class="field-row">
          <label for="searchPlayer">Search:</label>
          <input id="searchPlayer" placeholder="Type part of a name…" style="min-width:160px;" />

          <label for="playerSelect">Player:</label>
          <select id="playerSelect" style="min-width:260px;">
            <option>Loading players…</option>
          </select>
        </div>

        <div class="field-row">
          <label for="horizon">Gameweeks:</label>
          <input id="horizon" type="number" value="3" min="1" max="6" style="width:60px;" />

          <button id="predictBtn">Predict</button>
        </div>

        <div id="status" class="muted"></div>
        <div id="error" class="error"></div>

        <table id="resultTable" style="display:none;">
          <thead>
            <tr>
              <th>Gameweek</th>
              <th>Blended Pred</th>
              <th>Model Raw</th>
            </tr>
          </thead>
          <tbody id="resultBody"></tbody>
        </table>

        <canvas id="pointsChart" height="120"></canvas>
      </div>

      <div class="card">
        <h2>Model Metrics</h2>
        <p class="muted">
          These values come from evaluating the models on your historical dataset (MAE/RMSE in points).
          Lower is better.
        </p>
        <table class="metrics-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>MAE</th>
              <th>RMSE</th>
            </tr>
          </thead>
          <tbody>
            {metrics_rows}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>2. Top Picks for Next N Gameweeks</h2>
      <p class="muted">
        For each player we predict points over the next N gameweeks (same blended method),
        then sort by total predicted points. We filter out low-minutes players to avoid weird one-week punts.
      </p>

      <div class="field-row">
        <label for="tpHorizon">Gameweeks:</label>
        <input id="tpHorizon" type="number" value="3" min="1" max="6" style="width:60px;" />

        <label for="tpTopk">Show Top:</label>
        <input id="tpTopk" type="number" value="10" min="5" max="50" style="width:70px;" />

        <label><input type="checkbox" id="tpIncludeDEF" /> Include DEF</label>
        <label><input type="checkbox" id="tpIncludeGKP" /> Include GKP</label>

        <button id="topBtn">Compute Top Picks</button>
      </div>

      <div id="topStatus" class="muted"></div>
      <div id="topError" class="error"></div>

      <table id="topTable" style="display:none;">
        <thead>
          <tr>
            <th>#</th>
            <th>Player</th>
            <th>Team</th>
            <th>Pos</th>
            <th>Price</th>
            <th>Predicted Total</th>
            <th>Avg per GW</th>
          </tr>
        </thead>
        <tbody id="topBody"></tbody>
      </table>
    </div>
  </div>

  <script>
    const playerSelect = document.getElementById("playerSelect");
    const searchInput  = document.getElementById("searchPlayer");
    const horizonInput = document.getElementById("horizon");
    const predictBtn   = document.getElementById("predictBtn");
    const statusEl     = document.getElementById("status");
    const errorEl      = document.getElementById("error");
    const tableEl      = document.getElementById("resultTable");
    const bodyEl       = document.getElementById("resultBody");

    const tpHorizon    = document.getElementById("tpHorizon");
    const tpTopk       = document.getElementById("tpTopk");
    const topBtn       = document.getElementById("topBtn");
    const topStatus    = document.getElementById("topStatus");
    const topError     = document.getElementById("topError");
    const topTable     = document.getElementById("topTable");
    const topBody      = document.getElementById("topBody");
    const tpIncludeDEF = document.getElementById("tpIncludeDEF");
    const tpIncludeGKP = document.getElementById("tpIncludeGKP");

    let pointsChart = null;
    let cachedPlayers = [];

    async function loadPlayers() {{
      try {{
        statusEl.innerHTML = "Loading players from FPL API…";
        errorEl.textContent = "";

        const resp = await fetch("/api/players");
        const data = await resp.json();
        if (!resp.ok) {{
          throw new Error(data.error || "Failed to load players");
        }}

        const players = data.players || [];
        cachedPlayers = players;

        playerSelect.innerHTML = "";
        for (const p of players) {{
          const opt = document.createElement("option");
          opt.value = p.id;
          opt.textContent = `${{p.name}} (${{p.team}}, ${{p.pos}}, £${{p.price_m}}m)`;
          playerSelect.appendChild(opt);
        }}

        statusEl.innerHTML = `Loaded ${{players.length}} players.`;
      }} catch (e) {{
        errorEl.textContent = "Error loading players: " + e.message;
        statusEl.innerHTML = "";
      }}
    }}

    function searchPlayer() {{
      const q = searchInput.value.trim().toLowerCase();
      if (!q || cachedPlayers.length === 0) return;

      const match = cachedPlayers.find(p => p.name.toLowerCase().includes(q));
      if (match) {{
        playerSelect.value = match.id;
      }}
    }}

    async function predict() {{
      errorEl.textContent = "";
      tableEl.style.display = "none";
      bodyEl.innerHTML = "";
      statusEl.innerHTML = "";

      const playerId = playerSelect.value;
      const horizon = parseInt(horizonInput.value, 10) || 3;

      if (!playerId) {{
        errorEl.textContent = "Please select a player.";
        return;
      }}

      statusEl.innerHTML = "Predicting…";

      try {{
        const resp = await fetch(`/api/predict?player_id=${{playerId}}&horizon=${{horizon}}`);
        const data = await resp.json();

        if (!resp.ok) {{
          throw new Error(data.error || "Prediction failed");
        }}

        const player = data.player;
        const gws = data.gws || [];
        const baseline = data.baseline || 0;
        const totalBlend = data.total_blend || 0;
        const totalRaw = data.total_raw || 0;

        const usedGws = gws.filter(r => r.pred !== null);
        const n = usedGws.length || 1;
        const avgBlend = (totalBlend / n).toFixed(2);
        const avgRaw   = (totalRaw / n).toFixed(2);
        const avgBase  = baseline.toFixed(2);

        statusEl.innerHTML =
          `Predictions for <strong>${{player.name}}</strong> (${{player.team}}, ${{player.pos}}, £${{player.price_m}}m).` +
          `<br/>Baseline roll5 avg: <strong>${{avgBase}}</strong> pts, ` +
          `model raw avg: <strong>${{avgRaw}}</strong> pts, blended avg: <strong>${{avgBlend}}</strong> pts.`;

        bodyEl.innerHTML = "";
        const labels = [];
        const values = [];

        for (const row of gws) {{
          const tr = document.createElement("tr");
          const gw = row.gw;
          let blended = row.pred;
          let raw = row.raw;

          const blendedText = (blended === null) ? "(no fixture)" : blended.toFixed(2);
          const rawText     = (raw === null) ? "-" : raw.toFixed(2);

          tr.innerHTML = `
            <td>${{gw}}</td>
            <td>${{blendedText}}</td>
            <td>${{rawText}}</td>
          `;
          bodyEl.appendChild(tr);

          labels.push("GW" + gw);
          values.push(blended === null ? 0 : blended);
        }}
        tableEl.style.display = "";

        const ctx = document.getElementById("pointsChart").getContext("2d");
        if (pointsChart) {{
          pointsChart.destroy();
        }}
        pointsChart = new Chart(ctx, {{
          type: "bar",
          data: {{
            labels: labels,
            datasets: [{{
              label: "Blended predicted points",
              data: values
            }}]
          }},
          options: {{
            responsive: true,
            plugins: {{
              legend: {{ display: false }}
            }},
            scales: {{
              y: {{
                beginAtZero: true,
                ticks: {{ stepSize: 2 }}
              }}
            }}
          }}
        }});

      }} catch (e) {{
        errorEl.textContent = "Error: " + e.message;
        statusEl.innerHTML = "";
      }}
    }}

    async function loadTopPicks() {{
      topError.textContent = "";
      topStatus.innerHTML = "Computing top picks… first run can take a bit while data caches.";
      topTable.style.display = "none";
      topBody.innerHTML = "";

      const horizon = parseInt(tpHorizon.value, 10) || 3;
      const topk    = parseInt(tpTopk.value, 10) || 10;

      let positions = ["MID", "FWD"];
      if (tpIncludeDEF.checked) positions.push("DEF");
      if (tpIncludeGKP.checked) positions.push("GKP");
      const posStr = encodeURIComponent(positions.join(","));

      try {{
        const resp = await fetch(`/api/top_picks?horizon=${{horizon}}&topk=${{topk}}&positions=${{posStr}}`);
        const data = await resp.json();
        if (!resp.ok) {{
          throw new Error(data.error || "Top picks failed");
        }}

        const picks = data.picks || [];
        const considered = data.total_considered || 0;
        const posUsed = data.positions || "MID,FWD";

        topStatus.innerHTML =
          `Showing top <strong>${{picks.length}}</strong> players (considered ${{considered}} candidates). ` +
          `Positions: <strong>${{posUsed}}</strong>.`;

        topBody.innerHTML = "";
        picks.forEach((p, idx) => {{
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td>${{idx + 1}}</td>
            <td>${{p.name}}</td>
            <td>${{p.team}}</td>
            <td>${{p.pos}}</td>
            <td>£${{p.price_m}}m</td>
            <td>${{p.total_pred}}</td>
            <td>${{p.avg_per_gw}}</td>
          `;
          topBody.appendChild(tr);
        }});
        topTable.style.display = "";

      }} catch (e) {{
        topError.textContent = "Error: " + e.message;
        topStatus.innerHTML = "";
      }}
    }}

    predictBtn.addEventListener("click", predict);
    searchInput.addEventListener("keyup", searchPlayer);
    topBtn.addEventListener("click", loadTopPicks);

    loadPlayers();
  </script>
</body>
</html>
"""


# ------------------------------------------------------
# Routes – API
# ------------------------------------------------------
@app.get("/api/players")
def api_players():
    """
    Lightweight list of players: id, name, team, pos, price.
    Used to populate the dropdown and for search.
    """
    global _players_meta, _teams_df

    bootstrap = fetch_bootstrap()

    if _teams_df is None:
        _teams_df = pd.DataFrame(bootstrap["teams"])[
            ["id", "strength_overall_home", "strength_overall_away"]
        ].rename(columns={"id": "team_id"})

    if _players_meta is None:
        team_name = {int(t["id"]): t["name"] for t in bootstrap["teams"]}
        pos_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

        elements = bootstrap["elements"]
        players = []
        for e in elements:
            eid = int(e["id"])
            name = e["web_name"]
            team = team_name.get(int(e["team"]), "Unknown")
            pos = pos_map.get(int(e["element_type"]), "?")
            price_m = round(float(e.get("now_cost", 0)) / 10.0, 1)
            players.append(
                {
                    "id": eid,
                    "name": name,
                    "team": team,
                    "pos": pos,
                    "price_m": price_m,
                }
            )

        players.sort(key=lambda p: p["name"])
        _players_meta = players

    return jsonify({"players": _players_meta})


@app.get("/api/predict")
def api_predict():
    """
    Predict next few gameweeks for a single player.
    Query:
      player_id (int, required)
      horizon (int, default 3, max 6)
    """
    global _model, _teams_df

    player_id = request.args.get("player_id", type=int)
    if not player_id:
        return jsonify({"error": "player_id is required"}), 400

    horizon = request.args.get("horizon", default=3, type=int)
    horizon = max(1, min(6, horizon))

    if _model is None:
        if not os.path.exists(CSV_PATH):
            return jsonify({"error": f"{CSV_PATH} not found. Run train_model.py first."}), 500
        _model = load_model_from_csv()

    bootstrap = fetch_bootstrap()

    if _teams_df is None:
        _teams_df = pd.DataFrame(bootstrap["teams"])[
            ["id", "strength_overall_home", "strength_overall_away"]
        ].rename(columns={"id": "team_id"})

    elements = bootstrap["elements"]
    row = next((e for e in elements if int(e["id"]) == player_id), None)
    if row is None:
        return jsonify({"error": f"Player {player_id} not found"}), 404

    team_name_map = {int(t["id"]): t["name"] for t in bootstrap["teams"]}
    pos_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

    player_info = {
        "id": player_id,
        "name": row["web_name"],
        "team": team_name_map.get(int(row["team"]), "Unknown"),
        "pos": pos_map.get(int(row["element_type"]), "?"),
        "price_m": round(float(row.get("now_cost", 0)) / 10.0, 1),
    }

    gw_ids = get_future_gws(bootstrap, horizon)
    rows, baseline, total_raw, total_blend = predict_player_gws(
        _model, player_id, row, gw_ids, _teams_df
    )

    gws_payload = []
    for r in rows:
        gws_payload.append(
            {
                "gw": r["gw"],
                "raw": None if r["raw"] is None else float(r["raw"]),
                "pred": None if r["pred"] is None else float(r["pred"]),
            }
        )

    return jsonify(
        {
            "player": player_info,
            "gws": gws_payload,
            "baseline": round(float(baseline), 2),
            "total_raw": round(float(total_raw), 2),
            "total_blend": round(float(total_blend), 2),
        }
    )


@app.get("/api/top_picks")
def api_top_picks():
    """
    Return top N players sorted by predicted total points over the next horizon GWs.

    Query:
      horizon   (int, default 3)
      topk      (int, default 10)
      positions (comma list, default "MID,FWD")
    """
    global _model, _teams_df

    horizon = request.args.get("horizon", default=3, type=int)
    topk = request.args.get("topk", default=10, type=int)
    positions_param = request.args.get("positions", default="MID,FWD")

    horizon = max(1, min(6, horizon))
    topk = max(1, min(100, topk))

    if _model is None:
        if not os.path.exists(CSV_PATH):
            return jsonify({"error": f"{CSV_PATH} not found. Run train_model.py first."}), 500
        _model = load_model_from_csv()

    bootstrap = fetch_bootstrap()

    if _teams_df is None:
        _teams_df = pd.DataFrame(bootstrap["teams"])[
            ["id", "strength_overall_home", "strength_overall_away"]
        ].rename(columns={"id": "team_id"})

    team_name_map = {int(t["id"]): t["name"] for t in bootstrap["teams"]}
    pos_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

    # positions filter
    allowed_pos = set()
    for p in positions_param.split(","):
        p = p.strip().upper()
        if p in {"GKP", "DEF", "MID", "FWD"}:
            allowed_pos.add(p)
    if not allowed_pos:
        allowed_pos = {"MID", "FWD"}

    gw_ids = get_future_gws(bootstrap, horizon)

    results: List[Dict[str, Any]] = []
    total_considered_raw = 0
    actually_considered = 0

    elements = bootstrap["elements"]

    for e in elements:
        total_considered_raw += 1
        try:
            pid = int(e["id"])
            pos_code = int(e["element_type"])
            pos = pos_map.get(pos_code, "?")
            if pos not in allowed_pos:
                continue

            summ = fetch_element_summary(pid)
            hist = pd.DataFrame(summ.get("history", []))

            # 1) require they actually play
            avg_minutes = last_n_mean(hist, "minutes", 5)
            appearances = int((hist.get("minutes", pd.Series([])) > 0).sum())
            if avg_minutes < 60 or appearances < 4:
                continue

            # 2) require some minimum recent points (baseline prior)
            baseline_points = last_n_mean(hist, "total_points", 5)
            if pos in ("MID", "FWD") and baseline_points < 3.5:
                continue
            if pos in ("DEF", "GKP") and baseline_points < 2.5:
                continue

            actually_considered += 1

            rows, baseline, total_raw, total_blend = predict_player_gws(
                _model, pid, e, gw_ids, _teams_df, pre_summ=summ, pre_hist=hist
            )
            if total_blend <= 0:
                continue

            price_m = round(float(e.get("now_cost", 0)) / 10.0, 1)
            avg_per_gw = total_blend / max(1, len(gw_ids))

            # price-aware score: boost premium attackers slightly
            beta = 0.4
            score = total_blend + beta * price_m

            results.append(
                {
                    "id": pid,
                    "name": e["web_name"],
                    "team": team_name_map.get(int(e["team"]), "Unknown"),
                    "pos": pos,
                    "price_m": price_m,
                    "total_pred": round(float(total_blend), 2),
                    "avg_per_gw": round(float(avg_per_gw), 2),
                    "score": float(score),
                }
            )
        except Exception as exc:
            print(f"Error while scoring player {e.get('web_name')}: {exc}")

    results.sort(key=lambda r: -r["score"])
    picks = results[:topk]

    return jsonify(
        {
            "horizon": horizon,
            "topk": len(picks),
            "total_candidates_raw": total_considered_raw,
            "total_considered": actually_considered,
            "positions": ",".join(sorted(allowed_pos)),
            "picks": [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "team": p["team"],
                    "pos": p["pos"],
                    "price_m": p["price_m"],
                    "total_pred": p["total_pred"],
                    "avg_per_gw": p["avg_per_gw"],
                }
                for p in picks
            ],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
