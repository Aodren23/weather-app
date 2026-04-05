from datetime import datetime, timedelta, timezone

import pandas as pd
import numpy as np

import requests

import torch
import torch.nn as nn
import torch.nn.functional as F

import joblib

import streamlit as st

import pytz


CITIES = {
    "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
    "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
    "Dolisie": {"latitude": -4.1991, "longitude": 12.6675},
}

FEATURE_COLUMNS = [
    "rain",
    "precipitation",
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover_low",
    "cloud_cover_mid",
    "vapour_pressure_deficit",
]

FINAL_COLUMNS = [
    "time",
    "grid_row",
    "grid_col",
    "latitude",
    "longitude",
    "is_city_cell",
    "rain",
    "precipitation",
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover_low",
    "cloud_cover_mid",
    "vapour_pressure_deficit",
]

MODEL_FEATURES = [
    "rain",
    "temperature_2m_local",
    "relative_humidity_2m_local",
    "dew_point_2m_local",
    "surface_pressure_local",
    "cloud_cover_low_local",
    "cloud_cover_mid_local",
    "vapour_pressure_deficit_local",
    "precip_max_upstream",
    "temp_max_upstream",
    "vpd_min_upstream",
    "pressure_min_upstream",
    "wind_speed_max_upstream",
    "temp_max_upstream_6h",
    "vpd_min_upstream_6h",
    "precip_max_upstream_3h",
    "pressure_drop_3h",
    "trigger_flag",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "rainy_season",
    "wind_x_10m",
    "wind_y_10m"
]

MODEL_PATH = "JModel/final_model_weights.pth"
SCALER_PATH = "JModel/scaler.joblib"

SEQ_LEN = 3
VAL_THRESHOLD = 0.7578694224357605
DEVICE = "cpu"

class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, rnn_out):
        w = self.attn(rnn_out).squeeze(-1)   # [B,T]
        w = torch.softmax(w, dim=1)
        context = torch.sum(rnn_out * w.unsqueeze(-1), dim=1)
        return context, w


class DualHeadRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=1, dropout=0.2605557533181882, rnn_type="LSTM"):
        super().__init__()
        self.rnn_type = rnn_type.upper()
        RNN = nn.GRU if self.rnn_type == "GRU" else nn.LSTM

        self.rnn = RNN(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )

        self.attn = AttentionPooling(hidden_dim)

        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):
        rnn_out, _ = self.rnn(x)
        context, attn_w = self.attn(rnn_out)

        logits = self.cls_head(context).squeeze(-1)
        amount = F.softplus(self.reg_head(context).squeeze(-1))

        return logits, amount, attn_w


@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)


@st.cache_resource
def load_model():
    model = DualHeadRNN(
        input_dim=len(MODEL_FEATURES),
        hidden_dim=256,
        num_layers=1,
        dropout=0.2605557533181882,
        rnn_type="LSTM",
    )
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


def build_prediction_input(final_df, feature_list, seq_len=3):
    if final_df is None or final_df.empty:
        raise ValueError("No engineered data available.")
    if len(final_df) < seq_len:
        raise ValueError(f"Need at least {seq_len} rows for prediction.")

    x_df = final_df.tail(seq_len)[feature_list].copy()
    x = x_df.values.astype(np.float32)     # (3, 25)
    x = np.expand_dims(x, axis=0)          # (1, 3, 25)
    return x, x_df


def scale_sequence(x, scaler):
    original_shape = x.shape               # (1, 3, 25)
    x_2d = x.reshape(-1, x.shape[-1])      # (3, 25)
    x_scaled = scaler.transform(x_2d)
    x_scaled = x_scaled.reshape(original_shape)
    return x_scaled


def run_model_prediction(model, x_scaled, device="cpu"):
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(device)

    with torch.no_grad():
        logits, amount, attn_w = model(x_tensor)
        prob = torch.sigmoid(logits).item()
        rain_amount = amount.item()
        attn_weights = attn_w.squeeze(0).cpu().numpy()

    return prob, rain_amount, attn_weights


# --------------------------- Build Grid ---------------------------
# ------------------------------------------------------------------

def build_upstream_grid(city_name, CITIES, n_rows=3, n_cols=6, step_deg=0.1):
    city_lat = CITIES[city_name]["latitude"]
    city_lon = CITIES[city_name]["longitude"]

    middle_row = n_rows // 2
    row_offsets = [i - middle_row for i in range(n_rows)]
    col_offsets = list(range(n_cols))

    points = []
    for r_idx, r_off in enumerate(row_offsets):
        for c_idx, c_off in enumerate(col_offsets):
            points.append({
                "grid_row": r_idx,
                "grid_col": c_idx,
                "latitude": round(city_lat + r_off * step_deg, 4),
                "longitude": round(city_lon + c_off * step_deg, 4),
                "is_city_cell": (r_idx == middle_row and c_idx == 0),
            })
    return points


# --------------------------- Fetch Data ---------------------------
# ------------------------------------------------------------------

import requests
import pandas as pd
from datetime import datetime, timedelta
import pytz

def fetch_grid_historical_data(grid_points, hours_back=24):
    tz = pytz.timezone("Africa/Brazzaville")
    now_local = datetime.now(tz)

    start_date = (now_local - timedelta(days=2)).strftime("%Y-%m-%d")
    end_date = now_local.strftime("%Y-%m-%d")

    all_rows = []

    for point in grid_points:
        params = {
            "latitude": point["latitude"],
            "longitude": point["longitude"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join([
                "rain",
                "precipitation",
                "temperature_2m",
                "relative_humidity_2m",
                "dew_point_2m",
                "surface_pressure",
                "wind_speed_10m",
                "wind_direction_10m",
                "cloud_cover_low",
                "cloud_cover_mid",
                "vapour_pressure_deficit",
            ]),
            "timezone": "auto",
        }

        response = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        hourly = data["hourly"]

        for i, ts in enumerate(hourly["time"]):
            all_rows.append({
                "time": ts,
                "grid_row": point["grid_row"],
                "grid_col": point["grid_col"],
                "latitude": point["latitude"],
                "longitude": point["longitude"],
                "is_city_cell": point["is_city_cell"],
                "rain": hourly["rain"][i],
                "precipitation": hourly["precipitation"][i],
                "temperature_2m": hourly["temperature_2m"][i],
                "relative_humidity_2m": hourly["relative_humidity_2m"][i],
                "dew_point_2m": hourly["dew_point_2m"][i],
                "surface_pressure": hourly["surface_pressure"][i],
                "wind_speed_10m": hourly["wind_speed_10m"][i],
                "wind_direction_10m": hourly["wind_direction_10m"][i],
                "cloud_cover_low": hourly["cloud_cover_low"][i],
                "cloud_cover_mid": hourly["cloud_cover_mid"][i],
                "vapour_pressure_deficit": hourly["vapour_pressure_deficit"][i],
            })

    df = pd.DataFrame(all_rows)
    df["time"] = pd.to_datetime(df["time"])

    return df.sort_values(["time", "grid_row", "grid_col"]).reset_index(drop=True)


# --------------------------- Filter Data --------------------------
# ------------------------------------------------------------------

from datetime import datetime, timedelta, timezone

def filter_by_congo_time(df_grid):
    brazzaville_tz = timezone(timedelta(hours=1))
    current_time = datetime.now(brazzaville_tz)

    if current_time.minute >= 30:
        rounded = current_time.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    else:
        rounded = current_time.replace(minute=0, second=0, microsecond=0)

    rounded_time = datetime(
        rounded.year, rounded.month, rounded.day, rounded.hour, 0, 0
    )

    df_filtered = df_grid[df_grid["time"] <= rounded_time].copy()

    if df_filtered.empty:
        raise ValueError("No valid data after time filtering.")

    return df_filtered, rounded_time


# ------------------------------ Pivot ----------------------------
# ------------------------------------------------------------------

def pivot_grid_to_wide(df_grid):
    df = df_grid.copy()
    df["time"] = pd.to_datetime(df["time"])

    cell_map = (
        df[["grid_row", "grid_col", "is_city_cell"]]
        .drop_duplicates()
        .sort_values(["grid_row", "grid_col"])
        .reset_index(drop=True)
    )
    cell_map["location_id"] = range(len(cell_map))

    city_rows = cell_map[cell_map["is_city_cell"] == True]
    if city_rows.empty:
        raise ValueError("No city cell found.")
    target_id = int(city_rows.iloc[0]["location_id"])

    df = df.merge(
        cell_map[["grid_row", "grid_col", "location_id"]],
        on=["grid_row", "grid_col"],
        how="left"
    )

    value_cols = [
        "rain","precipitation","temperature_2m","relative_humidity_2m",
        "dew_point_2m","surface_pressure","wind_speed_10m",
        "wind_direction_10m","cloud_cover_low","cloud_cover_mid",
        "vapour_pressure_deficit"
    ]

    df = df[["time", "location_id"] + value_cols]

    df_wide = df.pivot(index="time", columns="location_id")
    df_wide.columns = [f"{col[0]}({col[1]})" for col in df_wide.columns]

    df_wide = df_wide.reset_index().sort_values("time").reset_index(drop=True)

    return df_wide, target_id, cell_map


# ---------------------- Feature Ingineering -----------------------
# ------------------------------------------------------------------

import numpy as np

def build_final_features(df_wide, target_id, cell_map):
    df = df_wide.copy()

    city_col = cell_map[cell_map["location_id"] == target_id].iloc[0]["grid_col"]
    upstream_ids = cell_map[cell_map["grid_col"] > city_col]["location_id"].tolist()

    # LOCAL FEATURES
    for col in df.columns:
        if f"({target_id})" in col and col != "time":
            df.rename(columns={col: col.split("(")[0] + "_local"}, inplace=True)

    def upstream_cols(var):
        return [
            c for c in df.columns
            if c.startswith(var + "(")
            and int(c.split("(")[1].rstrip(")")) in upstream_ids
        ]

    precip_cols = upstream_cols("precipitation")
    temp_cols = upstream_cols("temperature_2m")
    vpd_cols = upstream_cols("vapour_pressure_deficit")
    pressure_cols = upstream_cols("surface_pressure")
    wind_cols = upstream_cols("wind_speed_10m")
    rh_cols = upstream_cols("relative_humidity_2m")

    # AGGREGATES
    df["precip_max_upstream"] = df[precip_cols].max(axis=1)
    df["temp_max_upstream"] = df[temp_cols].max(axis=1)
    df["vpd_min_upstream"] = df[vpd_cols].min(axis=1)
    df["pressure_min_upstream"] = df[pressure_cols].min(axis=1)
    df["wind_speed_max_upstream"] = df[wind_cols].max(axis=1)

    # TEMPORAL
    df["temp_max_upstream_6h"] = df["temp_max_upstream"].rolling(6, min_periods=1).max()
    df["vpd_min_upstream_6h"] = df["vpd_min_upstream"].rolling(6, min_periods=1).min()
    df["precip_max_upstream_3h"] = df["precip_max_upstream"].rolling(3, min_periods=1).max()
    df["pressure_drop_3h"] = df["pressure_min_upstream"] - df["pressure_min_upstream"].shift(3)

    # TRIGGER
    p_drop = df[pressure_cols].diff().min(axis=1)
    t_drop = df[temp_cols].diff().min(axis=1)
    rh_rise = df[rh_cols].diff().max(axis=1)

    df["trigger_flag"] = ((p_drop < -1.8) | (t_drop < -3.0) | (rh_rise > 25)).astype(int)

    # CALENDAR
    df["hour_sin"] = np.sin(2*np.pi*df["time"].dt.hour/24)
    df["hour_cos"] = np.cos(2*np.pi*df["time"].dt.hour/24)
    df["month_sin"] = np.sin(2*np.pi*df["time"].dt.month/12)
    df["month_cos"] = np.cos(2*np.pi*df["time"].dt.month/12)
    df["rainy_season"] = df["time"].dt.month.isin([3,4,10,11]).astype(int)

    # Wind decomposition from local wind speed + direction
    df["wind_x_10m"] = df["wind_speed_10m_local"] * np.cos(np.deg2rad(df["wind_direction_10m_local"]))
    df["wind_y_10m"] = df["wind_speed_10m_local"] * np.sin(np.deg2rad(df["wind_direction_10m_local"]))

    df["rain"] = df["precipitation_local"]

    # features = [
    #     "precipitation_local","temperature_2m_local","relative_humidity_2m_local",
    #     "dew_point_2m_local","surface_pressure_local","wind_speed_10m_local",
    #     "wind_direction_10m_local","cloud_cover_low_local","cloud_cover_mid_local",
    #     "vapour_pressure_deficit_local",
    #     "precip_max_upstream","temp_max_upstream","vpd_min_upstream",
    #     "pressure_min_upstream","wind_speed_max_upstream",
    #     "temp_max_upstream_6h","vpd_min_upstream_6h","precip_max_upstream_3h",
    #     "pressure_drop_3h",
    #     "trigger_flag","hour_sin","hour_cos","month_sin","month_cos","rainy_season"
    # ]

    features = [
    "rain",
    "temperature_2m_local",
    "relative_humidity_2m_local",
    "dew_point_2m_local",
    "surface_pressure_local",
    "cloud_cover_low_local",
    "cloud_cover_mid_local",
    "vapour_pressure_deficit_local",
    "precip_max_upstream",
    "temp_max_upstream",
    "vpd_min_upstream",
    "pressure_min_upstream",
    "wind_speed_max_upstream",
    "temp_max_upstream_6h",
    "vpd_min_upstream_6h",
    "precip_max_upstream_3h",
    "pressure_drop_3h",
    "trigger_flag",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "rainy_season",
    "wind_x_10m",
    "wind_y_10m"
]

    final = df[["time"] + features].dropna().reset_index(drop=True)

    return final, features



# ---------------------- Feature Ingineering -----------------------
# ------------------------------------------------------------------

def show_predict():
    
    st.title("Predict")

    if "final" not in st.session_state:
        st.session_state.final = None
    if "model_features" not in st.session_state:
        st.session_state.model_features = None
    if "selected_city" not in st.session_state:
        st.session_state.selected_city = None
        # st.title("Rain Prediction")

    expander = st.expander("See explanation")
    expander.write('''
        To generate a prediction, the app first needs to collect and process recent weather data. 
        Click **'Get data'** to load the necessary information 
        used by the model. Once this step is completed, the prediction button will be enabled."
    ''')
    st.divider()


    city = st.selectbox("Choose a city", list(CITIES.keys()))

    if st.button("Get data"):

        status = st.empty()

        try:
            # -----------------------------
            # STEP 1: GRID
            # -----------------------------
            status.info("🔄 Building grid...")

            grid_points = build_upstream_grid(
                city_name=city,
                CITIES=CITIES,
                n_rows=3,
                n_cols=6,
                step_deg=0.1,
            )

            # -----------------------------
            # STEP 2: FETCH
            # -----------------------------
            status.info("🌍 Fetching weather data from Open-Meteo...")

            with st.spinner("Fetching data... please wait ⏳"):
                df_grid = fetch_grid_historical_data(
                    grid_points=grid_points,
                    hours_back=24,
                )

            # -----------------------------
            # STEP 3: TIME FILTER
            # -----------------------------
            status.info("⏱️ Adjusting data to Brazzaville time...")

            df_grid, rounded_time = filter_by_congo_time(df_grid)

            # -----------------------------
            # STEP 4: PIVOT
            # -----------------------------
            status.info("🔄 Pivoting data...")

            df_wide, target_id, cell_map = pivot_grid_to_wide(df_grid)

            # -----------------------------
            # STEP 5: FEATURE ENGINEERING
            # -----------------------------
            status.info("⚙️ Engineering features...")

            final, model_features = build_final_features(
                df_wide,
                target_id,
                cell_map
            )

            st.session_state.final = final
            st.session_state.model_features = MODEL_FEATURES
            st.session_state.selected_city = city

            status.success("✅ Data ready!")

            # -----------------------------
            # DISPLAY
            # -----------------------------
            # st.subheader("Cell map")
            # st.dataframe(cell_map, width='content')

            st.write(f"Target city location_id: {target_id}")

            st.subheader("Final engineered table")
            st.dataframe(final, width='content')

            st.subheader("All grid points")
            st.dataframe(df_grid[FINAL_COLUMNS], width='content')

            latest_time = df_grid["time"].max()
            latest_grid = df_grid[df_grid["time"] == latest_time].copy()

            # st.subheader("Latest usable grid snapshot")
            # st.dataframe(latest_grid[FINAL_COLUMNS], width='content')

            # st.subheader("Wide table")
            # st.dataframe(df_wide, width='content')

            st.write(f"Selected city: {city}")
            # st.write(f"Total grid cells: {len(grid_points)}")
            st.write(f"Brazzaville rounded time used: {rounded_time}")
            st.write(f"Latest available time after filtering: {latest_time}")

            # st.write("Final columns:", list(final.columns))
            # st.write(len(features))
            # st.write(features)
            # st.write(final.tail(3)[features])

        except Exception as e:
            status.error("❌ Failed to fetch data")
            st.error(f"Error: {e}")

        st.markdown("---")

    if st.session_state.final is None:
        st.info("Fetch upstream grid data first to enable prediction.")

    predict_disabled = st.session_state.final is None

    st.divider()

    if st.button("Predict rain", disabled=predict_disabled):
        try:
            final_df = st.session_state.final
            feature_list = st.session_state.model_features

            if final_df is None:
                st.warning("Please fetch data first.")
                return

            with st.spinner("Preparing prediction input..."):
                x, x_df = build_prediction_input(final_df, feature_list, seq_len=SEQ_LEN)

                scaler = load_scaler()
                x_scaled = scale_sequence(x, scaler)

                model = load_model()
                prob, rain_amount, attn_weights = run_model_prediction(model, x_scaled, device=DEVICE)

            is_rain = prob >= VAL_THRESHOLD

            st.success("Prediction complete.")

            st.subheader("Input used for prediction")
            st.dataframe(x_df, use_container_width=True)

            st.subheader("Prediction result")
            st.write(f"City: {st.session_state.selected_city}")
            st.write(f"Rain probability: {prob:.3f}")
            # st.write(f"Decision threshold: {VAL_THRESHOLD:.3f}")
            st.write(f"Rain predicted: {'Yes' if is_rain else 'No'}")
            st.write(f"Predicted rain amount: {rain_amount:.3f} mm")

            # st.subheader("Attention weights across the 3 timesteps")
            # attn_df = {
            #     "timestep": [1, 2, 3],
            #     "attention_weight": attn_weights.tolist()
            # }
            # st.dataframe(attn_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

