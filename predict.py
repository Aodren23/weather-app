# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# /////////////////////                     CA MARCHE                  //////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
      
import streamlit as st
import pandas as pd
import numpy as np
import requests
import pickle
from datetime import datetime, timedelta, timezone
import torch.nn.functional as F

from sklearn.preprocessing import StandardScaler # Import StandardScaler
import json
import torch
import torch.nn as nn

import os
import joblib

import streamlit as st
import pandas as pd
import requests
from datetime import datetime, timedelta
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
        st.title("Rain Prediction")

    expander = st.expander("See explanation")
    expander.write('''
        To generate a prediction, the app first needs to collect and process recent weather data. 
        Click **'Get upstream grid data'** to load the necessary information 
        used by the model. Once this step is completed, the prediction button will be enabled."
    ''')
    st.divider()


    city = st.selectbox("Choose a city", list(CITIES.keys()))

    if st.button("Get upstream grid data"):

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
            st.subheader("Cell map")
            st.dataframe(cell_map, use_container_width=True)

            st.write(f"Target city location_id: {target_id}")

            st.subheader("Final engineered table")
            st.dataframe(final, use_container_width=True)

            st.subheader("All grid points")
            st.dataframe(df_grid[FINAL_COLUMNS], use_container_width=True)

            latest_time = df_grid["time"].max()
            latest_grid = df_grid[df_grid["time"] == latest_time].copy()

            st.subheader("Latest usable grid snapshot")
            st.dataframe(latest_grid[FINAL_COLUMNS], use_container_width=True)

            st.subheader("Wide table")
            st.dataframe(df_wide, use_container_width=True)

            st.write(f"Selected city: {city}")
            st.write(f"Total grid cells: {len(grid_points)}")
            st.write(f"Brazzaville rounded time used: {rounded_time}")
            st.write(f"Latest available time after filtering: {latest_time}")

            st.write("Final columns:", list(final.columns))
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
            st.write(f"Decision threshold: {VAL_THRESHOLD:.3f}")
            st.write(f"Rain predicted: {'Yes' if is_rain else 'No'}")
            st.write(f"Predicted rain amount: {rain_amount:.3f} mm")

            st.subheader("Attention weights across the 3 timesteps")
            attn_df = {
                "timestep": [1, 2, 3],
                "attention_weight": attn_weights.tolist()
            }
            st.dataframe(attn_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")






# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if st.button("Get upstream grid data"):

#         status = st.empty()  # placeholder for dynamic messages

#         try:
#             status.info("🔄 Building grid...")

#             grid_points = build_upstream_grid(
#                 city_name=city,
#                 n_rows=3,
#                 n_cols=6,
#                 step_deg=0.1,
#             )

#             status.info("🌍 Fetching weather data from Open-Meteo...")

#             # spinner during API calls
#             with st.spinner("Fetching data... please wait ⏳"):
#                 df_grid = fetch_grid_historical_data(
#                     grid_points=grid_points,
#                     hours_back=24,
#                 )

#             status.info("⏱️ Adjusting data to Brazzaville time...")

#             df_wide, target_id, cell_map = pivot_grid_to_wide(df_grid)

#             final, df_features_full, model_features = build_final_features(
#                 df_wide,
#                 target_id,
#                 cell_map
#             )
            
#             st.subheader("Cell map")
#             st.dataframe(cell_map, use_container_width=True)

#             st.write(f"Target city location_id: {target_id}")

#             st.subheader("Final engineered table")
#             st.dataframe(final, use_container_width=True)



#             status.success("✅ Data ready!")

#             # -----------------------------
#             # DISPLAY
#             # -----------------------------
#             st.subheader("All grid points")
#             st.dataframe(df_grid[FINAL_COLUMNS], use_container_width=True)

#             latest_time = df_grid["time"].max()
#             latest_grid = df_grid[df_grid["time"] == latest_time].copy()

#             st.subheader("Latest usable grid snapshot")
#             st.dataframe(latest_grid[FINAL_COLUMNS], use_container_width=True)

#             st.subheader("Wide table")
#             st.dataframe(df_wide, use_container_width=True)


#             st.write(f"Selected city: {city}")
#             st.write(f"Total grid cells: {len(grid_points)}")
#             st.write(f"Brazzaville rounded time used: {rounded_time}")
#             st.write(f"Latest available time after filtering: {latest_time}")

#         except Exception as e:
#             status.error("❌ Failed to fetch data")
#             st.error(f"Error: {e}")























# CITIES = {
#     "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
#     "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
#     "Dolisie": {"latitude": -4.1991, "longitude": 12.6675},
# }

# FEATURE_COLUMNS = [
#     "rain",
#     "precipitation",
#     "temperature_2m",
#     "relative_humidity_2m",
#     "dew_point_2m",
#     "surface_pressure",
#     "wind_speed_10m",
#     "wind_direction_10m",
#     "cloud_cover_low",
#     "cloud_cover_mid",
#     "vapour_pressure_deficit",
# ]

# FINAL_COLUMNS = [
#     "time",
#     "grid_row",
#     "grid_col",
#     "latitude",
#     "longitude",
#     "is_city_cell",
#     "rain",
#     "precipitation",
#     "temperature_2m",
#     "relative_humidity_2m",
#     "dew_point_2m",
#     "surface_pressure",
#     "wind_speed_10m",
#     "wind_direction_10m",
#     "cloud_cover_low",
#     "cloud_cover_mid",
#     "vapour_pressure_deficit",
# ]



# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # /////////////////////                     CA MARCHE                  //////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
# # ///////////////////////////////////////////////////////////////////////////////////////////
  

# def build_upstream_grid(city_name, CITIES, n_rows=3, n_cols=6, step_deg=0.1):
#     city_lat = CITIES[city_name]["latitude"]
#     city_lon = CITIES[city_name]["longitude"]

#     middle_row = n_rows // 2
#     row_offsets = [i - middle_row for i in range(n_rows)]
#     col_offsets = list(range(n_cols))

#     points = []
#     for r_idx, r_off in enumerate(row_offsets):
#         for c_idx, c_off in enumerate(col_offsets):
#             points.append({
#                 "grid_row": r_idx,
#                 "grid_col": c_idx,
#                 "latitude": round(city_lat + r_off * step_deg, 4),
#                 "longitude": round(city_lon + c_off * step_deg, 4),
#                 "is_city_cell": (r_idx == middle_row and c_idx == 0),
#             })
#     return points

# def build_final_features(df_wide: pd.DataFrame, target_id: int, cell_map: pd.DataFrame):
#     """
#     Create local features from target_id and upstream features
#     using only cells where grid_col > city_grid_col.
#     """
#     df_wide = df_wide.copy()

#     # Find city grid_col
#     city_info = cell_map[cell_map["location_id"] == target_id].iloc[0]
#     city_grid_col = city_info["grid_col"]

#     # Upstream = only cells to the east of the city
#     upstream_ids = cell_map[cell_map["grid_col"] > city_grid_col]["location_id"].tolist()

#     # Create _local columns
#     local_pattern = f"({target_id})"
#     for col in df_wide.columns:
#         if local_pattern in col and col != "time":
#             clean_name = col.split("(")[0].strip()
#             df_wide.rename(columns={col: clean_name + "_local"}, inplace=True)

#     # Helper to collect upstream columns
#     def upstream_cols(var_name):
#         cols = []
#         for c in df_wide.columns:
#             if c.startswith(f"{var_name}("):
#                 try:
#                     loc_id = int(c.split("(")[1].rstrip(")"))
#                     if loc_id in upstream_ids:
#                         cols.append(c)
#                 except:
#                     pass
#         return cols

#     precip_cols = upstream_cols("precipitation")
#     temp_cols = upstream_cols("temperature_2m")
#     vpd_cols = upstream_cols("vapour_pressure_deficit")
#     pressure_cols = upstream_cols("surface_pressure")
#     wind_cols = upstream_cols("wind_speed_10m")
#     rh_cols = upstream_cols("relative_humidity_2m")

#     # Upstream aggregates
#     df_wide["precip_max_upstream"] = df_wide[precip_cols].max(axis=1)
#     df_wide["temp_max_upstream"] = df_wide[temp_cols].max(axis=1)
#     df_wide["vpd_min_upstream"] = df_wide[vpd_cols].min(axis=1)
#     df_wide["pressure_min_upstream"] = df_wide[pressure_cols].min(axis=1)
#     df_wide["wind_speed_max_upstream"] = df_wide[wind_cols].max(axis=1)

#     # Temporal features
#     df_wide["temp_max_upstream_6h"] = df_wide["temp_max_upstream"].rolling(6, min_periods=1).max()
#     df_wide["vpd_min_upstream_6h"] = df_wide["vpd_min_upstream"].rolling(6, min_periods=1).min()
#     df_wide["precip_max_upstream_3h"] = df_wide["precip_max_upstream"].rolling(3, min_periods=1).max()
#     df_wide["pressure_drop_3h"] = df_wide["pressure_min_upstream"] - df_wide["pressure_min_upstream"].shift(3)

#     # Trigger flag
#     p_drop = df_wide[pressure_cols].diff().min(axis=1)
#     t_drop = df_wide[temp_cols].diff().min(axis=1)
#     rh_rise = df_wide[rh_cols].diff().max(axis=1)

#     df_wide["trigger_flag"] = (
#         (p_drop < -1.8) |
#         (t_drop < -3.0) |
#         (rh_rise > 25.0)
#     ).astype(int)

#     # Calendar features
#     df_wide["hour_sin"] = np.sin(2 * np.pi * df_wide["time"].dt.hour / 24)
#     df_wide["hour_cos"] = np.cos(2 * np.pi * df_wide["time"].dt.hour / 24)
#     df_wide["month_sin"] = np.sin(2 * np.pi * df_wide["time"].dt.month / 12)
#     df_wide["month_cos"] = np.cos(2 * np.pi * df_wide["time"].dt.month / 12)
#     df_wide["rainy_season"] = df_wide["time"].dt.month.isin([3, 4, 10, 11]).astype(int)

#     # Target
#     df_wide["rain"] = df_wide["precipitation_local"]

#     features = [
#         "precipitation_local",
#         "temperature_2m_local",
#         "relative_humidity_2m_local",
#         "dew_point_2m_local",
#         "surface_pressure_local",
#         "wind_speed_10m_local",
#         "wind_direction_10m_local",
#         "cloud_cover_low_local",
#         "cloud_cover_mid_local",
#         "vapour_pressure_deficit_local",

#         "precip_max_upstream",
#         "temp_max_upstream",
#         "vpd_min_upstream",
#         "pressure_min_upstream",
#         "wind_speed_max_upstream",

#         "temp_max_upstream_6h",
#         "vpd_min_upstream_6h",
#         "precip_max_upstream_3h",
#         "pressure_drop_3h",

#         "trigger_flag",
#         "hour_sin",
#         "hour_cos",
#         "month_sin",
#         "month_cos",
#         "rainy_season",
#     ]

#     final = df_wide[["time", "rain"] + features].dropna().reset_index(drop=True)

#     return final, df_wide, features

# def fetch_grid_historical_data(grid_points, hours_back=24):
#     """
#     Fetch recent historical hourly data for every grid point.
#     """
#     tz = pytz.timezone("Africa/Brazzaville")
#     now_local = datetime.now(tz)

#     start_date = (now_local - timedelta(days=2)).strftime("%Y-%m-%d")
#     end_date = now_local.strftime("%Y-%m-%d")

#     all_rows = []

#     for point in grid_points:
#         params = {
#             "latitude": point["latitude"],
#             "longitude": point["longitude"],
#             "start_date": start_date,
#             "end_date": end_date,
#             "hourly": ",".join([
#                 "rain",
#                 "precipitation",
#                 "temperature_2m",
#                 "relative_humidity_2m",
#                 "dew_point_2m",
#                 "surface_pressure",
#                 "wind_speed_10m",
#                 "wind_direction_10m",
#                 "cloud_cover_low",
#                 "cloud_cover_mid",
#                 "vapour_pressure_deficit",
#             ]),
#             "timezone": "auto",
#         }

#         response = requests.get(
#             "https://archive-api.open-meteo.com/v1/archive",
#             params=params,
#             timeout=30,
#         )
#         response.raise_for_status()
#         data = response.json()
#         hourly = data["hourly"]

#         times = hourly["time"]

#         for i, ts in enumerate(times):
#             all_rows.append({
#                 "time": ts,
#                 "grid_row": point["grid_row"],
#                 "grid_col": point["grid_col"],
#                 "latitude": point["latitude"],
#                 "longitude": point["longitude"],
#                 "is_city_cell": point["is_city_cell"],
#                 "rain": hourly["rain"][i],
#                 "precipitation": hourly["precipitation"][i],
#                 "temperature_2m": hourly["temperature_2m"][i],
#                 "relative_humidity_2m": hourly["relative_humidity_2m"][i],
#                 "dew_point_2m": hourly["dew_point_2m"][i],
#                 "surface_pressure": hourly["surface_pressure"][i],
#                 "wind_speed_10m": hourly["wind_speed_10m"][i],
#                 "wind_direction_10m": hourly["wind_direction_10m"][i],
#                 "cloud_cover_low": hourly["cloud_cover_low"][i],
#                 "cloud_cover_mid": hourly["cloud_cover_mid"][i],
#                 "vapour_pressure_deficit": hourly["vapour_pressure_deficit"][i],
#             })

#     df = pd.DataFrame(all_rows)
#     df["time"] = pd.to_datetime(df["time"])
#     df = df.sort_values(["time", "grid_row", "grid_col"]).reset_index(drop=True)

#     latest_times = sorted(df["time"].unique())[-hours_back:]
#     df = df[df["time"].isin(latest_times)].reset_index(drop=True)

#     return df

# def filter_by_congo_time(df_grid: pd.DataFrame):
#     """
#     Cut the dataframe using Brazzaville time (UTC+1).

#     Rule:
#     - get current Brazzaville time
#     - if minutes >= 30, round up to next hour
#     - keep rows with time <= rounded_time
#     """
#     brazzaville_tz = timezone(timedelta(hours=1))

#     current_time = datetime.now(brazzaville_tz)

#     hour = current_time.hour
#     minutes = current_time.minute
#     day = current_time.day
#     month = current_time.month
#     year = current_time.year

#     if minutes >= 30:
#         rounded_base = current_time.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
#     else:
#         rounded_base = current_time.replace(minute=0, second=0, microsecond=0)

#     rounded_time = datetime(
#         rounded_base.year,
#         rounded_base.month,
#         rounded_base.day,
#         rounded_base.hour,
#         0,
#         0
#     )

#     df_filtered = df_grid[df_grid["time"] <= rounded_time].copy()

#     if df_filtered.empty:
#         raise ValueError("No valid data after Brazzaville time filtering.")

#     return df_filtered, rounded_time

# def pivot_grid_to_wide(df_grid: pd.DataFrame):
#     """
#     Convert long grid data to wide format and also return:
#     - target_id: location_id of the selected city cell
#     - cell_map: mapping between grid position and location_id

#     Requires:
#     time, grid_row, grid_col, is_city_cell, and weather feature columns
#     """
#     df = df_grid.copy()
#     df["time"] = pd.to_datetime(df["time"])

#     # Build stable cell map
#     cell_map = (
#         df[["grid_row", "grid_col", "is_city_cell"]]
#         .drop_duplicates()
#         .sort_values(["grid_row", "grid_col"])
#         .reset_index(drop=True)
#     )
#     cell_map["location_id"] = range(len(cell_map))

#     # Find selected city location_id
#     city_rows = cell_map[cell_map["is_city_cell"] == True]
#     if city_rows.empty:
#         raise ValueError("No city cell found in df_grid.")
#     target_id = int(city_rows.iloc[0]["location_id"])

#     # Merge location_id back into long dataframe
#     df = df.merge(
#         cell_map[["grid_row", "grid_col", "location_id"]],
#         on=["grid_row", "grid_col"],
#         how="left"
#     )

#     value_cols = [
#         "rain",
#         "precipitation",
#         "temperature_2m",
#         "relative_humidity_2m",
#         "dew_point_2m",
#         "surface_pressure",
#         "wind_speed_10m",
#         "wind_direction_10m",
#         "cloud_cover_low",
#         "cloud_cover_mid",
#         "vapour_pressure_deficit",
#     ]

#     df = df[["time", "location_id"] + value_cols].copy()

#     # Pivot
#     df_wide = df.pivot(index="time", columns="location_id")

#     # Flatten columns: precipitation(0), temperature_2m(0), ...
#     df_wide.columns = [f"{col[0]}({col[1]})" for col in df_wide.columns]

#     df_wide = df_wide.reset_index().sort_values("time").reset_index(drop=True)

#     return df_wide, target_id, cell_map

# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if st.button("Get upstream grid data"):

#         status = st.empty()  # placeholder for dynamic messages

#         try:
#             status.info("🔄 Building grid...")

#             grid_points = build_upstream_grid(
#                 city_name=city,
#                 n_rows=3,
#                 n_cols=6,
#                 step_deg=0.1,
#             )

#             status.info("🌍 Fetching weather data from Open-Meteo...")

#             # spinner during API calls
#             with st.spinner("Fetching data... please wait ⏳"):
#                 df_grid = fetch_grid_historical_data(
#                     grid_points=grid_points,
#                     hours_back=24,
#                 )

#             status.info("⏱️ Adjusting data to Brazzaville time...")

#             df_wide, target_id, cell_map = pivot_grid_to_wide(df_grid)

#             final, df_features_full, model_features = build_final_features(
#                 df_wide,
#                 target_id,
#                 cell_map
#             )
            
#             st.subheader("Cell map")
#             st.dataframe(cell_map, use_container_width=True)

#             st.write(f"Target city location_id: {target_id}")

#             st.subheader("Final engineered table")
#             st.dataframe(final, use_container_width=True)



#             status.success("✅ Data ready!")

#             # -----------------------------
#             # DISPLAY
#             # -----------------------------
#             st.subheader("All grid points")
#             st.dataframe(df_grid[FINAL_COLUMNS], use_container_width=True)

#             latest_time = df_grid["time"].max()
#             latest_grid = df_grid[df_grid["time"] == latest_time].copy()

#             st.subheader("Latest usable grid snapshot")
#             st.dataframe(latest_grid[FINAL_COLUMNS], use_container_width=True)

#             st.subheader("Wide table")
#             st.dataframe(df_wide, use_container_width=True)


#             st.write(f"Selected city: {city}")
#             st.write(f"Total grid cells: {len(grid_points)}")
#             st.write(f"Brazzaville rounded time used: {rounded_time}")
#             st.write(f"Latest available time after filtering: {latest_time}")

#         except Exception as e:
#             status.error("❌ Failed to fetch data")
#             st.error(f"Error: {e}")

# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# /////////////////////                     CA MARCHE                  //////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
  








# # /////////////////////////////////////////////////////
# def build_upstream_grid(city_name, n_rows=3, n_cols=6, step_deg=0.1):
#     """
#     Build a grid with:
#     - city at far-left middle cell
#     - upstream cells extending eastward (to the right)

#     For n_rows=3 and n_cols=6:
#     total cells = 18
#     """
#     city_lat = CITIES[city_name]["latitude"]
#     city_lon = CITIES[city_name]["longitude"]

#     middle_row = n_rows // 2
#     row_offsets = [i - middle_row for i in range(n_rows)]   # [-1, 0, 1] for 3 rows
#     col_offsets = list(range(n_cols))                       # [0, 1, 2, 3, 4, 5]

#     points = []
#     for r_idx, r_off in enumerate(row_offsets):
#         for c_idx, c_off in enumerate(col_offsets):
#             lat = city_lat + r_off * step_deg
#             lon = city_lon + c_off * step_deg

#             points.append({
#                 "grid_row": r_idx,
#                 "grid_col": c_idx,
#                 "latitude": round(lat, 4),
#                 "longitude": round(lon, 4),
#                 "is_city_cell": (r_idx == middle_row and c_idx == 0),
#             })

#     return points


# def fetch_grid_historical_data(grid_points, hours_back=24):
#     """
#     Fetch recent historical hourly data for every grid point.
#     """
#     tz = pytz.timezone("Africa/Brazzaville")
#     now_local = datetime.now(tz)

#     start_date = (now_local - timedelta(days=2)).strftime("%Y-%m-%d")
#     end_date = now_local.strftime("%Y-%m-%d")

#     all_rows = []

#     for point in grid_points:
#         params = {
#             "latitude": point["latitude"],
#             "longitude": point["longitude"],
#             "start_date": start_date,
#             "end_date": end_date,
#             "hourly": ",".join([
#                 "rain",
#                 "precipitation",
#                 "temperature_2m",
#                 "relative_humidity_2m",
#                 "dew_point_2m",
#                 "surface_pressure",
#                 "wind_speed_10m",
#                 "wind_direction_10m",
#                 "cloud_cover_low",
#                 "cloud_cover_mid",
#                 "vapour_pressure_deficit",
#             ]),
#             "timezone": "auto",
#         }

#         response = requests.get(
#             "https://archive-api.open-meteo.com/v1/archive",
#             params=params,
#             timeout=30,
#         )
#         response.raise_for_status()
#         data = response.json()
#         hourly = data["hourly"]

#         times = hourly["time"]

#         for i, ts in enumerate(times):
#             all_rows.append({
#                 "time": ts,
#                 "grid_row": point["grid_row"],
#                 "grid_col": point["grid_col"],
#                 "latitude": point["latitude"],
#                 "longitude": point["longitude"],
#                 "is_city_cell": point["is_city_cell"],
#                 "rain": hourly["rain"][i],
#                 "precipitation": hourly["precipitation"][i],
#                 "temperature_2m": hourly["temperature_2m"][i],
#                 "relative_humidity_2m": hourly["relative_humidity_2m"][i],
#                 "dew_point_2m": hourly["dew_point_2m"][i],
#                 "surface_pressure": hourly["surface_pressure"][i],
#                 "wind_speed_10m": hourly["wind_speed_10m"][i],
#                 "wind_direction_10m": hourly["wind_direction_10m"][i],
#                 "cloud_cover_low": hourly["cloud_cover_low"][i],
#                 "cloud_cover_mid": hourly["cloud_cover_mid"][i],
#                 "vapour_pressure_deficit": hourly["vapour_pressure_deficit"][i],
#             })

#     df = pd.DataFrame(all_rows)
#     df["time"] = pd.to_datetime(df["time"])
#     df = df.sort_values(["time", "grid_row", "grid_col"]).reset_index(drop=True)

#     latest_times = sorted(df["time"].unique())[-hours_back:]
#     df = df[df["time"].isin(latest_times)].reset_index(drop=True)

#     return df

# from datetime import datetime, timedelta
# import pytz
# import pandas as pd

# from datetime import datetime, timedelta, timezone
# import pandas as pd

# def filter_by_congo_time(df_grid: pd.DataFrame):
#     """
#     Cut the dataframe using Brazzaville time (UTC+1).

#     Rule:
#     - get current Brazzaville time
#     - if minutes >= 30, round up to next hour
#     - keep rows with time <= rounded_time
#     """
#     brazzaville_tz = timezone(timedelta(hours=1))

#     current_time = datetime.now(brazzaville_tz)

#     hour = current_time.hour
#     minutes = current_time.minute
#     day = current_time.day
#     month = current_time.month
#     year = current_time.year

#     if minutes >= 30:
#         rounded_base = current_time.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
#     else:
#         rounded_base = current_time.replace(minute=0, second=0, microsecond=0)

#     rounded_time = datetime(
#         rounded_base.year,
#         rounded_base.month,
#         rounded_base.day,
#         rounded_base.hour,
#         0,
#         0
#     )

#     df_filtered = df_grid[df_grid["time"] <= rounded_time].copy()

#     if df_filtered.empty:
#         raise ValueError("No valid data after Brazzaville time filtering.")

#     return df_filtered, rounded_time


# def pivot_grid_to_wide(df_grid: pd.DataFrame) -> pd.DataFrame:
#     """
#     Convert long-format grid data into wide format.

#     Input expected:
#     - time
#     - grid_row
#     - grid_col
#     - weather feature columns

#     Output example columns:
#     - precipitation(0)
#     - temperature_2m(0)
#     - precipitation(1)
#     - ...
#     """
#     df = df_grid.copy()
#     df["time"] = pd.to_datetime(df["time"])

#     # Create a stable location id from grid position
#     # Example for a 3x6 grid:
#     # (0,0)->0, (0,1)->1, ..., (1,0)->6, ...
#     df["location_id"] = (
#         df.sort_values(["grid_row", "grid_col"])
#           .groupby(["grid_row", "grid_col"], sort=True)
#           .ngroup()
#     )

#     # Keep only the columns we want to pivot
#     value_cols = [
#         "rain",
#         "precipitation",
#         "temperature_2m",
#         "relative_humidity_2m",
#         "dew_point_2m",
#         "surface_pressure",
#         "wind_speed_10m",
#         "wind_direction_10m",
#         "cloud_cover_low",
#         "cloud_cover_mid",
#         "vapour_pressure_deficit",
#     ]

#     pivot_cols = ["time", "location_id"] + value_cols
#     df = df[pivot_cols].copy()

#     # Pivot to wide
#     df_wide = df.pivot(index="time", columns="location_id")

#     # Flatten MultiIndex columns:
#     # ("precipitation", 0) -> "precipitation(0)"
#     df_wide.columns = [f"{col[0]}({col[1]})" for col in df_wide.columns]

#     # Bring time back as a normal column
#     df_wide = df_wide.reset_index().sort_values("time").reset_index(drop=True)

#     return df_wide

# def build_final_features(df_wide: pd.DataFrame, target_id: int, cell_map: pd.DataFrame):
#     """
#     Uses target_id + cell_map to:
#     - identify city position
#     - compute upstream ONLY for cells with grid_col > city_grid_col
#     """

#     df_wide = df_wide.copy()

#     # --------------------------------------------------------------
#     # 1. Find city grid position
#     # --------------------------------------------------------------
#     city_info = cell_map[cell_map["location_id"] == target_id].iloc[0]
#     city_col = city_info["grid_col"]

#     # --------------------------------------------------------------
#     # 2. Identify upstream location_ids (east of city)
#     # --------------------------------------------------------------
#     upstream_ids = cell_map[cell_map["grid_col"] > city_col]["location_id"].tolist()

#     # --------------------------------------------------------------
#     # 3. Create _local columns
#     # --------------------------------------------------------------
#     local_pattern = f"({target_id})"

#     for col in df_wide.columns:
#         if local_pattern in col and col != "time":
#             clean_name = col.split("(")[0].strip()
#             df_wide.rename(columns={col: clean_name + "_local"}, inplace=True)

#     # --------------------------------------------------------------
#     # 4. Helper: get upstream columns ONLY
#     # --------------------------------------------------------------
#     def upstream_cols(var_name):
#         cols = []
#         for c in df_wide.columns:
#             if c.startswith(f"{var_name}("):
#                 try:
#                     loc_id = int(c.split("(")[1].rstrip(")"))
#                     if loc_id in upstream_ids:
#                         cols.append(c)
#                 except:
#                     pass
#         return cols

#     precip_cols = upstream_cols("precipitation")
#     temp_cols = upstream_cols("temperature_2m")
#     vpd_cols = upstream_cols("vapour_pressure_deficit")
#     pressure_cols = upstream_cols("surface_pressure")
#     wind_cols = upstream_cols("wind_speed_10m")
#     rh_cols = upstream_cols("relative_humidity_2m")

#     # --------------------------------------------------------------
#     # 5. Upstream aggregates (ONLY EAST CELLS)
#     # --------------------------------------------------------------
#     df_wide["precip_max_upstream"] = df_wide[precip_cols].max(axis=1)
#     df_wide["temp_max_upstream"] = df_wide[temp_cols].max(axis=1)
#     df_wide["vpd_min_upstream"] = df_wide[vpd_cols].min(axis=1)
#     df_wide["pressure_min_upstream"] = df_wide[pressure_cols].min(axis=1)
#     df_wide["wind_speed_max_upstream"] = df_wide[wind_cols].max(axis=1)

#     # --------------------------------------------------------------
#     # 6. Temporal features
#     # --------------------------------------------------------------
#     df_wide["temp_max_upstream_6h"] = df_wide["temp_max_upstream"].rolling(6, min_periods=1).max()
#     df_wide["vpd_min_upstream_6h"] = df_wide["vpd_min_upstream"].rolling(6, min_periods=1).min()
#     df_wide["precip_max_upstream_3h"] = df_wide["precip_max_upstream"].rolling(3, min_periods=1).max()
#     df_wide["pressure_drop_3h"] = df_wide["pressure_min_upstream"] - df_wide["pressure_min_upstream"].shift(3)

#     # --------------------------------------------------------------
#     # 7. Trigger flag
#     # --------------------------------------------------------------
#     p_drop = df_wide[pressure_cols].diff().min(axis=1)
#     t_drop = df_wide[temp_cols].diff().min(axis=1)
#     rh_rise = df_wide[rh_cols].diff().max(axis=1)

#     df_wide["trigger_flag"] = (
#         (p_drop < -1.8) |
#         (t_drop < -3.0) |
#         (rh_rise > 25.0)
#     ).astype(int)

#     # --------------------------------------------------------------
#     # 8. Calendar features
#     # --------------------------------------------------------------
#     df_wide["hour_sin"] = np.sin(2 * np.pi * df_wide["time"].dt.hour / 24)
#     df_wide["hour_cos"] = np.cos(2 * np.pi * df_wide["time"].dt.hour / 24)
#     df_wide["month_sin"] = np.sin(2 * np.pi * df_wide["time"].dt.month / 12)
#     df_wide["month_cos"] = np.cos(2 * np.pi * df_wide["time"].dt.month / 12)
#     df_wide["rainy_season"] = df_wide["time"].dt.month.isin([3, 4, 10, 11]).astype(int)

#     # --------------------------------------------------------------
#     # 9. Target
#     # --------------------------------------------------------------
#     df_wide["rain"] = df_wide["precipitation_local"]

#     # --------------------------------------------------------------
#     # 10. Final features
#     # --------------------------------------------------------------
#     features = [
#         "precipitation_local",
#         "temperature_2m_local",
#         "relative_humidity_2m_local",
#         "dew_point_2m_local",
#         "surface_pressure_local",
#         "wind_speed_10m_local",
#         "wind_direction_10m_local",
#         "cloud_cover_low_local",
#         "cloud_cover_mid_local",
#         "vapour_pressure_deficit_local",

#         "precip_max_upstream",
#         "temp_max_upstream",
#         "vpd_min_upstream",
#         "pressure_min_upstream",
#         "wind_speed_max_upstream",

#         "temp_max_upstream_6h",
#         "vpd_min_upstream_6h",
#         "precip_max_upstream_3h",
#         "pressure_drop_3h",

#         "trigger_flag",
#         "hour_sin",
#         "hour_cos",
#         "month_sin",
#         "month_cos",
#         "rainy_season",
#     ]

#     final = df_wide[["time", "rain"] + features].dropna().reset_index(drop=True)

#     return final, df_wide, features














# //////////////////////////////////////////////////////////
# def filter_by_congo_time(df_grid: pd.DataFrame) -> pd.DataFrame:
#     """
#     Filters df_grid to keep only valid timestamps based on Congo current time.

#     Rule:
#     - if minute < 30 → use previous hour
#     - if minute >= 30 → use current hour
#     """

#     tz = pytz.timezone("Africa/Brazzaville")
#     now_local = datetime.now(tz)

#     # determine target usable hour
#     if now_local.minute < 30:
#         target_time = now_local.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
#     else:
#         target_time = now_local.replace(minute=0, second=0, microsecond=0)

#     target_time_naive = pd.Timestamp(target_time).tz_localize(None)

#     # keep only times <= target_time
#     df_filtered = df_grid[df_grid["time"] <= target_time_naive].copy()

#     if df_filtered.empty:
#         raise ValueError("No valid data after time filtering.")

#     return df_filtered, target_time_naive


# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if st.button("Get upstream grid data"):
#         try:
#             grid_points = build_upstream_grid(
#                 city_name=city,
#                 n_rows=3,
#                 n_cols=6,
#                 step_deg=0.1,
#             )

#             df_grid = fetch_grid_historical_data(
#                 grid_points=grid_points,
#                 hours_back=24,
#             )

#             # df_grid, target_time = filter_by_congo_time(df_grid)

#             st.success("Grid data downloaded successfully.")

#             final_columns = [
#                 "time",
#                 "grid_row",
#                 "grid_col",
#                 "latitude",
#                 "longitude",
#                 "is_city_cell",
#                 "rain",
#                 "precipitation",
#                 "temperature_2m",
#                 "relative_humidity_2m",
#                 "dew_point_2m",
#                 "surface_pressure",
#                 "wind_speed_10m",
#                 "wind_direction_10m",
#                 "cloud_cover_low",
#                 "cloud_cover_mid",
#                 "vapour_pressure_deficit",
#             ]

#             st.subheader("All grid points")
#             st.dataframe(df_grid[final_columns], use_container_width=True)

#             latest_time = df_grid["time"].max()
#             latest_grid = df_grid[df_grid["time"] == latest_time][final_columns].copy()

#             st.subheader("Latest grid snapshot")
#             st.dataframe(latest_grid, use_container_width=True)

#             st.write(f"Selected city: {city}")
#             st.write(f"Total grid cells: {len(grid_points)}")
#             st.write(f"Latest timestamp: {latest_time}")

#         except Exception as e:
#             st.error(f"Failed to fetch grid data: {e}")

# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if st.button("Get upstream grid data"):
#         try:
#             grid_points = build_upstream_grid(
#                 city_name=city,
#                 n_rows=3,
#                 n_cols=6,
#                 step_deg=0.1,
#             )

#             df_grid = fetch_grid_historical_data(
#                 grid_points=grid_points,
#                 hours_back=24,
#             )

#             # cut data according to current Congo time
#             df_grid, target_time = filter_by_congo_time(df_grid)

#             st.success("Grid data downloaded successfully.")

#             st.subheader("All grid points")
#             st.dataframe(df_grid[FINAL_COLUMNS], width='stretch')

#             latest_time = df_grid["time"].max()
#             latest_grid = df_grid[df_grid["time"] == latest_time].copy()

#             st.subheader("Latest usable grid snapshot")
#             st.dataframe(latest_grid[FINAL_COLUMNS], width='stretch')

#             st.write(f"Selected city: {city}")
#             st.write(f"Total grid cells: {len(grid_points)}")
#             st.write(f"Congo target time used: {target_time}")
#             st.write(f"Latest available time after filtering: {latest_time}")

#         except Exception as e:
#             st.error(f"Failed to fetch grid data: {e}")




# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if st.button("Get upstream grid data"):
#         try:
#             grid_points = build_upstream_grid(
#                 city_name=city,
#                 n_rows=3,
#                 n_cols=6,
#                 step_deg=0.1,
#             )

#             df_grid = fetch_grid_historical_data(
#                 grid_points=grid_points,
#                 hours_back=24,
#             )

#             # filter using Brazzaville time
#             df_grid, rounded_time = filter_by_congo_time(df_grid)

#             st.success("Grid data downloaded successfully.")

#             st.subheader("All grid points")
#             st.dataframe(df_grid[FINAL_COLUMNS], use_container_width=True)

#             latest_time = df_grid["time"].max()
#             latest_grid = df_grid[df_grid["time"] == latest_time].copy()

#             st.subheader("Latest usable grid snapshot")
#             st.dataframe(latest_grid[FINAL_COLUMNS], use_container_width=True)

#             st.write(f"Selected city: {city}")
#             st.write(f"Total grid cells: {len(grid_points)}")
#             st.write(f"Brazzaville rounded time used: {rounded_time}")
#             st.write(f"Latest available time after filtering: {latest_time}")

#         except Exception as e:
#             st.error(f"Failed to fetch grid data: {e}")

# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if st.button("Get upstream grid data"):

#         status = st.empty()  # placeholder for dynamic messages

#         try:
#             status.info("🔄 Building grid...")

#             grid_points = build_upstream_grid(
#                 city_name=city,
#                 n_rows=3,
#                 n_cols=6,
#                 step_deg=0.1,
#             )

#             status.info("🌍 Fetching weather data from Open-Meteo...")

#             # spinner during API calls
#             with st.spinner("Fetching data... please wait ⏳"):
#                 df_grid = fetch_grid_historical_data(
#                     grid_points=grid_points,
#                     hours_back=24,
#                 )

#             status.info("⏱️ Adjusting data to Brazzaville time...")

#             # df_grid, rounded_time = filter_by_congo_time(df_grid)

#             # df_grid, rounded_time = filter_by_congo_time(df_grid)

#             # df_wide = pivot_grid_to_wide(df_grid)

#             # st.subheader("Wide table")
#             # st.dataframe(df_wide, use_container_width=True)



#             df_grid, rounded_time = filter_by_congo_time(df_grid)

#             df_wide, target_id, cell_map = pivot_grid_to_wide_with_target(df_grid)

#             final, df_features_full, model_features = build_final_features(
#                 df_wide,
#                 target_id,
#                 cell_map
#             )




#             status.success("✅ Data ready!")

#             # -----------------------------
#             # DISPLAY
#             # -----------------------------
#             st.subheader("All grid points")
#             st.dataframe(df_grid[FINAL_COLUMNS], use_container_width=True)

#             latest_time = df_grid["time"].max()
#             latest_grid = df_grid[df_grid["time"] == latest_time].copy()

#             st.subheader("Latest usable grid snapshot")
#             st.dataframe(latest_grid[FINAL_COLUMNS], use_container_width=True)

#             st.subheader("Wide table")
#             st.dataframe(df_wide, use_container_width=True)


#             st.write(f"Selected city: {city}")
#             st.write(f"Total grid cells: {len(grid_points)}")
#             st.write(f"Brazzaville rounded time used: {rounded_time}")
#             st.write(f"Latest available time after filtering: {latest_time}")

#         except Exception as e:
#             status.error("❌ Failed to fetch data")
#             st.error(f"Error: {e}")



# ici























# st.write("ok")
# import streamlit as st
# import pandas as pd
# import requests
# from datetime import datetime, timedelta
# import pytz

# CITIES = {
#     "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
#     "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
#     "Dolisie": {"latitude": -4.1991, "longitude": 12.6675}
# }

# FEATURE_COLUMNS = [
#     "rain",
#     "precipitation_local",
#     "temperature_2m_local",
#     "relative_humidity_2m_local",
#     "dew_point_2m_local",
#     "surface_pressure_local",
#     "wind_speed_10m_local",
#     "wind_direction_10m_local",
#     "cloud_cover_low_local",
#     "cloud_cover_mid_local",
#     "vapour_pressure_deficit_local",
# ]

# def build_upstream_grid(city_name, n_rows=3, n_cols=6, step_deg=0.1):
#     """
#     Build a grid with:
#     - city at far-left middle cell
#     - upstream cells extending eastward (to the right)

#     Example with n_rows=3, n_cols=6:
#     3 x 6 = 18 cells
#     """
#     city_lat = CITIES[city_name]["latitude"]
#     city_lon = CITIES[city_name]["longitude"]

#     middle_row = n_rows // 2
#     row_offsets = [i - middle_row for i in range(n_rows)]   # e.g. [-1,0,1]
#     col_offsets = list(range(n_cols))                       # e.g. [0,1,2,3,4,5]

#     points = []
#     for r_idx, r_off in enumerate(row_offsets):
#         for c_idx, c_off in enumerate(col_offsets):
#             lat = city_lat + r_off * step_deg
#             lon = city_lon + c_off * step_deg

#             points.append({
#                 "grid_row": r_idx,
#                 "grid_col": c_idx,
#                 "latitude": round(lat, 4),
#                 "longitude": round(lon, 4),
#                 "is_city_cell": (r_idx == middle_row and c_idx == 0)
#             })
#     return points


# def fetch_grid_historical_data(grid_points, hours_back=24):
#     """
#     Fetch recent historical hourly data for all grid points.
#     """
#     tz = pytz.timezone("Africa/Brazzaville")
#     now_local = datetime.now(tz)

#     # enough history for seq_len=3 and display
#     start_date = (now_local - timedelta(days=2)).strftime("%Y-%m-%d")
#     end_date = now_local.strftime("%Y-%m-%d")

#     all_rows = []

#     for point in grid_points:
#         params = {
#             "latitude": point["latitude"],
#             "longitude": point["longitude"],
#             "start_date": start_date,
#             "end_date": end_date,
#             "hourly": ",".join([
#                 "rain",
#                 # "precipitation",
#                 "temperature_2m",
#                 "relative_humidity_2m",
#                 "dew_point_2m",
#                 "surface_pressure",
#                 "wind_speed_10m",
#                 "wind_direction_10m",
#                 "cloud_cover_low",
#                 "cloud_cover_mid",
#                 "vapour_pressure_deficit",
#             ]),
#             "timezone": "auto",
#         }

#         response = requests.get(
#             "https://archive-api.open-meteo.com/v1/archive",
#             params=params,
#             timeout=30
#         )
#         response.raise_for_status()
#         data = response.json()
#         hourly = data["hourly"]

#         times = hourly["time"]
#         for i, ts in enumerate(times):
#             all_rows.append({
#                 "time": ts,
#                 "grid_row": point["grid_row"],
#                 "grid_col": point["grid_col"],
#                 "latitude": point["latitude"],
#                 "longitude": point["longitude"],
#                 "is_city_cell": point["is_city_cell"],
#                 "rain": hourly["rain"][i],
#                 "precipitation_local": hourly["precipitation"][i],
#                 "temperature_2m_local": hourly["temperature_2m"][i],
#                 "relative_humidity_2m_local": hourly["relative_humidity_2m"][i],
#                 "dew_point_2m_local": hourly["dew_point_2m"][i],
#                 "surface_pressure_local": hourly["surface_pressure"][i],
#                 "wind_speed_10m_local": hourly["wind_speed_10m"][i],
#                 "wind_direction_10m_local": hourly["wind_direction_10m"][i],
#                 "cloud_cover_low_local": hourly["cloud_cover_low"][i],
#                 "cloud_cover_mid_local": hourly["cloud_cover_mid"][i],
#                 "vapour_pressure_deficit_local": hourly["vapour_pressure_deficit"][i],
#             })

#     df = pd.DataFrame(all_rows)
#     df["time"] = pd.to_datetime(df["time"])
#     df = df.sort_values(["time", "grid_row", "grid_col"]).reset_index(drop=True)

#     # keep only latest hours_back rows per grid point
#     latest_times = sorted(df["time"].unique())[-hours_back:]
#     df = df[df["time"].isin(latest_times)].reset_index(drop=True)

#     return df


# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if st.button("Get upstream grid data"):
#         try:
#             grid_points = build_upstream_grid(
#                 city_name=city,
#                 n_rows=3,
#                 n_cols=6,
#                 step_deg=0.1
#             )

#             df_grid = fetch_grid_historical_data(
#                 grid_points=grid_points,
#                 hours_back=24
#             )

#             st.success("Grid data downloaded successfully.")

#             # st.subheader("Grid data table")
#             # st.dataframe(df_grid, use_container_width=True)

#             # st.subheader("Latest timestamp only")
#             # latest_time = df_grid["time"].max()
#             # latest_df = df_grid[df_grid["time"] == latest_time].copy()
#             # st.dataframe(latest_df, use_container_width=True)

#             st.success("Grid data downloaded successfully.")

#             # final_columns = [
#             #     "time",
#             #     "rain",
#             #     "precipitation_local",
#             #     "temperature_2m_local",
#             #     "relative_humidity_2m_local",
#             #     "dew_point_2m_local",
#             #     "surface_pressure_local",
#             #     "wind_speed_10m_local",
#             #     "wind_direction_10m_local",
#             #     "cloud_cover_low_local",
#             #     "cloud_cover_mid_local",
#             #     "vapour_pressure_deficit_local",
#             # ]
#             final_columns = [
#                 "time",
#                 "grid_row",
#                 "grid_col",
#                 "latitude",
#                 "longitude",
#                 "is_city_cell",
#                 "rain",
#                 "precipitation_local",
#                 "temperature_2m_local",
#                 "relative_humidity_2m_local",
#                 "dew_point_2m_local",
#                 "surface_pressure_local",
#                 "wind_speed_10m_local",
#                 "wind_direction_10m_local",
#                 "cloud_cover_low_local",
#                 "cloud_cover_mid_local",
#                 "vapour_pressure_deficit_local",
#             ]

#             final_table = df_grid[final_columns].copy()
#             st.dataframe(final_table, use_container_width=True)

#             # final_table = df_grid[final_columns].copy()                                     

#             # st.subheader("Final weather table")
#             # st.dataframe(final_table, use_container_width=True)

#             # st.write("Grid shape at latest time:", latest_df.shape)
#             st.write("Expected cells:", 3 * 6)

#         except Exception as e:
#             st.error(f"Failed to fetch grid data: {e}")

































# import streamlit as st
# import pandas as pd
# import requests
# import numpy as np
# from datetime import datetime, timedelta
# import pytz
# import torch

# CITIES = {
#     "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
#     "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
#     "Dolisie": {"latitude": -4.1991, "longitude": 12.6675}
# }

# FEATURE_COLUMNS = [
#     "rain",
#     # "precipitation_local",
#     "temperature_2m_local",
#     "relative_humidity_2m_local",
#     "dew_point_2m_local",
#     "surface_pressure_local",
#     "wind_speed_10m_local",
#     "wind_direction_10m_local",
#     "cloud_cover_low_local",
#     "cloud_cover_mid_local",
#     "vapour_pressure_deficit_local",
# ]

# # ------------------------------------------------------------------------------------
# # Get recent historical data automatically in the background
# # ------------------------------------------------------------------------------------
# def get_recent_historical_data(city: str, hours_back: int = 24) -> pd.DataFrame:
#     """
#     Fetch recent hourly weather history automatically.
#     We compute start/end dates in code so the user does not enter dates.

#     hours_back=24 is more than enough to keep the latest 3 timesteps.
#     """
#     lat = CITIES[city]["latitude"]
#     lon = CITIES[city]["longitude"]

#     # Use Congo/Brazzaville timezone for cleaner local-hour interpretation
#     tz = pytz.timezone("Africa/Brazzaville")
#     now_local = datetime.now(tz)

#     start_date = (now_local - timedelta(days=2)).strftime("%Y-%m-%d")
#     end_date = now_local.strftime("%Y-%m-%d")

#     url = "https://archive-api.open-meteo.com/v1/archive"
#     params = {
#         "latitude": lat,
#         "longitude": lon,
#         "start_date": start_date,
#         "end_date": end_date,
#         "hourly": ",".join([
#             "rain",
#             "precipitation",
#             "temperature_2m",
#             "relative_humidity_2m",
#             "dew_point_2m",
#             "surface_pressure",
#             "wind_speed_10m",
#             "wind_direction_10m",
#             "cloud_cover_low",
#             "cloud_cover_mid",
#             "vapour_pressure_deficit",
#         ]),
#         "timezone": "auto",
#     }

#     response = requests.get(url, params=params, timeout=30)
#     response.raise_for_status()
#     data = response.json()
#     hourly = data["hourly"]

#     df = pd.DataFrame({
#         "time": hourly["time"],
#         "rain": hourly["rain"],
#         "precipitation_local": hourly["precipitation"],
#         "temperature_2m_local": hourly["temperature_2m"],
#         "relative_humidity_2m_local": hourly["relative_humidity_2m"],
#         "dew_point_2m_local": hourly["dew_point_2m"],
#         "surface_pressure_local": hourly["surface_pressure"],
#         "wind_speed_10m_local": hourly["wind_speed_10m"],
#         "wind_direction_10m_local": hourly["wind_direction_10m"],
#         "cloud_cover_low_local": hourly["cloud_cover_low"],
#         "cloud_cover_mid_local": hourly["cloud_cover_mid"],
#         "vapour_pressure_deficit_local": hourly["vapour_pressure_deficit"],
#     })

#     df["time"] = pd.to_datetime(df["time"])
#     df = df.sort_values("time").reset_index(drop=True)

#     # Keep only the most recent rows you care about in the app table
#     # but fetch more than 3 so you can debug preprocessing if needed.
#     return df.tail(hours_back).reset_index(drop=True)


# # ------------------------------------------------------------------------------------
# # Build the latest sequence for your trained RNN
# # ------------------------------------------------------------------------------------
# def make_latest_sequence(df: pd.DataFrame, seq_len: int = 3) -> np.ndarray:
#     """
#     Returns shape: [1, seq_len, n_features]
#     This matches what your model expects at inference time.
#     """
#     if len(df) < seq_len:
#         raise ValueError(f"Not enough rows to build a sequence of length {seq_len}.")

#     latest = df[FEATURE_COLUMNS].tail(seq_len).copy()

#     # Convert to numeric just in case
#     latest = latest.apply(pd.to_numeric, errors="coerce")

#     # Optional: handle missing values before scaling/modeling
#     latest = latest.ffill().bfill()

#     x = latest.values.astype(np.float32)   # [seq_len, n_features]
#     x = np.expand_dims(x, axis=0)          # [1, seq_len, n_features]
#     return x


# # ------------------------------------------------------------------------------------
# # Example: display in Streamlit
# # ------------------------------------------------------------------------------------
# # def show_predict():
# #     st.title("Rain Prediction")

# #     city = st.selectbox("Choose a city", list(CITIES.keys()))

# #     # Fetch automatically when city changes / page loads
# #     try:
# #         df = get_recent_historical_data(city, hours_back=24)

# #         st.subheader("Recent historical weather data")
# #         st.dataframe(df[["time"] + FEATURE_COLUMNS], use_container_width=True)

# #         seq_len = 3
# #         x_latest = make_latest_sequence(df, seq_len=seq_len)

# #         st.subheader("Latest 3-step sequence used by the model")
# #         st.dataframe(df[["time"] + FEATURE_COLUMNS].tail(seq_len), use_container_width=True)

# #         st.write("Model input shape:", x_latest.shape)  # should be [1, 3, 11]
# def show_predict():
#     st.title("Rain Prediction")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     if "weather_df" not in st.session_state:
#         st.session_state.weather_df = None
#     if "selected_city" not in st.session_state:
#         st.session_state.selected_city = None

#     if st.button("Get weather data"):
#         try:
#             df = get_recent_historical_data(city, hours_back=24)
#             st.session_state.weather_df = df
#             st.session_state.selected_city = city
#         except Exception as e:
#             st.error(f"Failed to load data: {e}")

#     if st.session_state.weather_df is not None and st.session_state.selected_city == city:
#         df = st.session_state.weather_df

#         st.subheader("Recent historical weather data")
#         st.dataframe(df[["time"] + FEATURE_COLUMNS], use_container_width=True)

#         seq_len = 3
#         x_latest = make_latest_sequence(df, seq_len=seq_len)

#         st.subheader("Latest 3-step sequence used by the model")
#         st.dataframe(df[["time"] + FEATURE_COLUMNS].tail(seq_len), use_container_width=True)

#         st.write("Model input shape:", x_latest.shape)  # should be [1, 3, 11]

        # -------------------------------------------------------
        # YOUR preprocessing goes here
        # Example:
        # x_2d = x_latest.reshape(-1, x_latest.shape[-1])
        # x_scaled = scaler.transform(x_2d).reshape(x_latest.shape)
        # -------------------------------------------------------

        # -------------------------------------------------------
        # YOUR model inference goes here
        # Example:
        #
        # model.eval()
        # with torch.no_grad():
        #     x_tensor = torch.tensor(x_latest, dtype=torch.float32).to(device)
        #     logits, amount, attn_w = model(x_tensor)
        #     prob = torch.sigmoid(logits).item()
        #     rain_amount = amount.item()
        #
        # st.write("Rain probability:", prob)
        # st.write("Predicted rain amount:", rain_amount)
        # -------------------------------------------------------

    # except Exception as e:
    #     st.error(f"Failed to load data: {e}")





# ////////////////////////////////////////////////////













# def show_predict():

#     CITIES = {
#         "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
#         "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
#         "Dolisie": {"latitude": -4.1991, "longitude": 12.6675}
#     }


# # ======================================  CLEAN DATAFRAME  ==========================================    
#     def get_weather_data(city):
#         # Function to fetch weather data

#         lat, lon = CITIES[city]["latitude"], CITIES[city]["longitude"]

#         url = (
#             f"https://api.open-meteo.com/v1/forecast?"
#             f"latitude={lat}&longitude={lon}"
#             f"&hourly=temperature_2m,relative_humidity_2m,rain,"
#             f"pressure_msl,vapour_pressure_deficit,"
#             f"wind_speed_10m,wind_direction_10m"
#             f"&timezone=auto&past_days=5&forecast_days=1"
#         )

#         response = requests.get(url)
#         if response.status_code == 200:
#             return response.json()["hourly"]  # Extract relevant weather data
#         else:
#             return None


# # ======================================  TRANSFORM DATA  ==========================================    
#     def transform_data(weather_data):
#         # Make the lags and other features
        
#         if weather_data is None:
#             return None
          
#         # Convert dictionary to DataFrame
#         # ------------------------------
#         df = pd.DataFrame(weather_data)

#         df = df.rename(columns={
#             'temperature_2m': 'temp_2m',
#             'relative_humidity_2m': 'rh_2m',
#             'surface_pressure': 'pressure_surface',
#             'vapour_pressure_deficit': 'vpd',
#             'wind_speed_10m': 'wind_speed_10m',
#             'wind_direction_10m': 'wind_dir_10m',
#         })

#         # Convert 'time' column to datetime format
#         # ------------------------------
#         df['time'] = pd.to_datetime(df['time'], errors='coerce')

#         # Time-based features
#         # -------------------
#         day = 24 * 60 * 60
#         year = 365.2425 * day
#         df["time_day_sin"] = np.sin(df["time"].map(pd.Timestamp.timestamp) * (2 * np.pi / day))
#         df["time_day_cos"] = np.cos(df["time"].map(pd.Timestamp.timestamp) * (2 * np.pi / day))
#         df["time_year_sin"] = np.sin(2 * np.pi * df["time"].map(pd.Timestamp.timestamp) / year)
#         df["time_year_cos"] = np.cos(2 * np.pi * df["time"].map(pd.Timestamp.timestamp) / year)

#         # Wind preprocessing
#         # -------------------
#         if 'wind_speed_10m' in df.columns and 'wind_dir_10m' in df.columns:
#             wv = df.pop('wind_speed_10m') / 3.6  # Convert km/h to m/s
#             wd_rad = df.pop('wind_dir_10m') * np.pi / 180
#             df['wind_x_10m'] = wv * np.cos(wd_rad)
#             df['wind_y_10m'] = wv * np.sin(wd_rad)

#         # Lag features for rain
#         # -------------------
#         lags = [1, 2, 3, 24]
#         for lag in lags:
#             df[f"rain_lag{lag}h"] = df["rain"].shift(lag)

#         # Rolling features for rain
#         # -------------------
#         rolling_configs = [
#             ("rain", 3, "mean"),
#             ("rain", 6, "mean"),
#             ("rain", 6, "std"),
#             ("rain", 24, "mean")
#         ]
#         for col, window, stat in rolling_configs:
#             df[f"{col}_roll{window}h_{stat}"] = df[col].shift(1).rolling(window=window, min_periods=1).agg(stat).fillna(0.0)

#         # Binary feature
#         # -------------------
#         df["rain_binary_lag1h"] = (df["rain_lag1h"] > 0.1).astype(int)
      
#         # Feature configurations
#         # -------------------
#         feature_configs = {
#             'rh_2m': {'lags': [1, 2, 3], 'rolling': [(3, 'mean'), (6, 'mean'), (6, 'std')]},
#             'temp_2m': {'lags': [1, 2, 3], 'rolling': [(3, 'mean'), (6, 'mean'), (6, 'std')]},
#             'pressure_msl': {'lags': [1, 3], 'rolling': [(3, 'mean'), (6, 'mean'), (6, 'std')]},
#             'vpd': {'lags': [1], 'rolling': [(3, 'mean')]},
#             # 'wind_x_10m': {'lags': [1, 3], 'rolling': [(3, 'mean'), (6, 'mean')]},
#             # 'wind_y_10m': {'lags': [1, 3], 'rolling': [(3, 'mean'), (6, 'mean')]}
#         }

#         # Create lag and rolling features
#         # -------------------
#         for col, config in feature_configs.items():
#             if col in df.columns:
#                 for lag in config.get('lags', []):
#                     df[f'{col}_lag{lag}h'] = df[col].shift(lag)
#                 for window, stat in config.get('rolling', []):
#                     df[f'{col}_roll{window}h_{stat}'] = df[col].shift(1).rolling(window=window, min_periods=1).agg(stat).fillna(0.0)

#         # Drop NaNs
#         # -------------------
#         df = df.dropna().reset_index(drop=True)
#         print(df.shape)

#         # Drop each unwanted column
#         # -------------------
#         df = df.drop('rain_lag2h', axis=1)
#         df = df.drop('rain_lag3h', axis=1)
#         df = df.drop('rain_lag24h', axis=1)
#         df = df.drop('rain_roll3h_mean', axis=1)
#         df = df.drop('rain_roll6h_mean', axis=1)
#         df = df.drop('rain_roll24h_mean', axis=1)
#         df = df.drop('rh_2m_lag1h', axis=1)
#         df = df.drop('rh_2m_lag2h', axis=1)
#         df = df.drop('rh_2m_lag3h', axis=1)
#         df = df.drop('rh_2m_roll3h_mean', axis=1)
#         df = df.drop('rh_2m_roll6h_mean', axis=1)
#         df = df.drop('rh_2m_roll6h_std', axis=1)
#         df = df.drop('temp_2m_lag2h', axis=1)
#         df = df.drop('temp_2m_roll3h_mean', axis=1)
#         df = df.drop('temp_2m_roll6h_std', axis=1)
#         df = df.drop('pressure_msl_lag1h', axis=1)
#         df = df.drop('pressure_msl_lag3h', axis=1)
#         df = df.drop('pressure_msl_roll3h_mean', axis=1)
#         df = df.drop('pressure_msl_roll6h_mean', axis=1)
#         df = df.drop('pressure_msl_roll6h_std', axis=1)
#         df = df.drop('vpd_roll3h_mean', axis=1)
#         # print(df.shape)

#         return df


# # ======================================  CLEAN DATAFRAME  ==========================================    
#     def clean_dataFrame(df):
#         # Cut undesired values

#         # Define Brazzaville timezone (UTC+1)
#         # ------------------------------
#         brazzaville_tz = timezone(timedelta(hours=1))

#         # Get current time in Brazzaville
#         # ------------------------------
#         current_time = datetime.now(brazzaville_tz)

#         # Extract hour and minutes
#         # ------------------------------
#         hour = current_time.hour
#         minutes = current_time.minute

#         # Round up if minutes are 30 or more
#         # ------------------------------
#         if minutes >= 30:
#             hour += 1

#         # Create a new datetime with rounded time
#         # ------------------------------
#         rounded_time = datetime(current_time.year, current_time.month, current_time.day, hour, 0, 0)
#         df_cleaned = df[df['time'] <= rounded_time]

#         return df_cleaned


# # ======================================  PREPROCESS THE DATA  ==========================================
#     def preprocess_data(df):
#         # Prepare the input tensor

#         # Loading
#         # -------------------
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#         BASE_DIR = os.path.dirname(__file__)
#         MODELS_DIR = os.path.join(BASE_DIR, "models")
#         scaler_path = os.path.join(MODELS_DIR, "scaler_full_dataset.pkl")
#         best_params_path = os.path.join(MODELS_DIR, "lstm_best_params.json")

#         # Load best parameters
#         # -------------------
#         with open(best_params_path, "r") as f:
#             best_params = json.load(f)

#         seq_len = best_params.get("seq_len", 24)  # fallback to 24
#         if seq_len is None:
#             raise ValueError("seq_len not found in lstm_best_params.json")

#         # Load scaler
#         # -------------------
#         try:
#             scaler = joblib.load(scaler_path)
#         except ModuleNotFoundError:
#             with open(scaler_path, 'rb') as f:
#                 scaler = pickle.load(f)

#         # Prepare Input Sequence
#         # -------------------
#         feature_cols = [c for c in df.columns if c not in ["time", "rain_next_hour", "rain_next_hour_binary"]]

#         if len(df) < seq_len:
#             raise ValueError(f"Dataframe has fewer rows ({len(df)}) than seq_len ({seq_len})")

#         # Take the last seq_len steps
#         # -------------------
#         df_input = df.tail(seq_len)
#         X_input = df_input[feature_cols].values

#         # print("Expected features:", scaler.n_features_in_)
#         # print("Received features:", len(feature_cols))
#         # print("Feature columns (in data):", feature_cols)

#         # Apply  scaling
#         # -------------------
#         X_scaled = scaler.transform(X_input)

#         # Reshape to [1, seq_len, n_features] for LSTM
#         # -------------------
#         X_seq = np.expand_dims(X_scaled, axis=0)

#         # Convert to torch tensor
#         # -------------------
#         X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(device)

#         return X_tensor






# # pb
# # ======================================  PREDICT  ==========================================
#     def predict(df):
        
#         # ==============================
#         # 1️⃣ Load artifacts
#         # ==============================
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#         # Paths (relative to this script)
#         BASE_DIR = os.path.dirname(__file__)
#         MODELS_DIR = os.path.join(BASE_DIR, "models")
#         # scaler_path = os.path.join(MODELS_DIR, "scaler_full_dataset.pkl")
#         # best_params_path = os.path.join(MODELS_DIR, "lstm_best_params.json")


#         # X_seq = preprocess(df)




#         # Load best params and models
#         # best_params = json.load(open("lstm_best_params.json", "r"))
#         # seq_len = best_params["seq_len"]
#         # input_size = 18  # update if your feature count differs

#         # ----- Classification Model -----
#         class LSTMClassifier(torch.nn.Module):
#             def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
#                 super().__init__()
#                 self.lstm = torch.nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
#                 self.dropout = torch.nn.Dropout(dropout)
#                 self.fc = torch.nn.Linear(hidden_size, 1)
#             def forward(self, x):
#                 out, (hn, cn) = self.lstm(x)
#                 last_hidden = out[:, -1, :]
#                 out = self.dropout(last_hidden)
#                 out = self.fc(out)
#                 return out, last_hidden

#         cls_model = LSTMClassifier(
#             input_size=input_size,
#             hidden_size=best_params["hidden_size"],
#             num_layers=best_params["num_layers"],
#             dropout=best_params["dropout"]
#         ).to(device)
#         cls_model.load_state_dict(torch.load("lstm_classifier.pth", map_location=device))
#         cls_model.eval()

#         # ----- Regression Model -----
#         class LSTMRegressor(torch.nn.Module):
#             def __init__(self, input_size, hidden_size=64, dropout=0.3):
#                 super().__init__()
#                 self.fc1 = torch.nn.Linear(input_size, hidden_size)
#                 self.relu = torch.nn.ReLU()
#                 self.dropout = torch.nn.Dropout(dropout)
#                 self.fc2 = torch.nn.Linear(hidden_size, 1)
#             def forward(self, x):
#                 x = self.relu(self.fc1(x))
#                 x = self.dropout(x)
#                 return self.fc2(x)

#         reg_model = LSTMRegressor(input_size=best_params["hidden_size"], hidden_size=64, dropout=0.3).to(device)
#         reg_model.load_state_dict(torch.load("lstm_regressor.pth", map_location=device))
#         reg_model.eval()




#         # Step 1️⃣ Classification - predict rain probability
#         cls_out, hidden = cls_model(X_seq)
#         rain_prob = torch.sigmoid(cls_out).item()

#         # Step 2️⃣ Conditional regression (only if significant probability)
#         if rain_prob < 0.3:
#             rain_mm = 0.0
#             weighted_forecast = 0.0
#             prediction_text = "🌤️ Low chance of rain — likely dry hour ahead."
#         else:
#             rain_mm = reg_model(hidden).item()
#             weighted_forecast = rain_prob * rain_mm
#             if rain_prob > 0.7:
#                 prediction_text = "🌧️ High chance of rain — possible showers ahead."
#             else:
#                 prediction_text = "🌦️ Moderate chance of light rain."

#         return rain_prob, rain_mm, weighted_forecast, prediction_text



# import streamlit as st
# import pandas as pd
# import requests
# # import numpy as np
# st.write("ok")

# CITIES = {
#     "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
#     "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
#     "Dolisie": {"latitude": -4.1991, "longitude": 12.6675},
# }

# FEATURE_COLUMNS = [
#     "rain",
#     "precipitation_local",
#     "temperature_2m_local",
#     "relative_humidity_2m_local",
#     "dew_point_2m_local",
#     "surface_pressure_local",
#     "wind_speed_10m_local",
#     "wind_direction_10m_local",
#     "cloud_cover_low_local",
#     "cloud_cover_mid_local",
#     "vapour_pressure_deficit_local",
# ]

# def get_historical_weather_data(city, start_date, end_date):
#     lat = CITIES[city]["latitude"]
#     lon = CITIES[city]["longitude"]

#     url = "https://archive-api.open-meteo.com/v1/archive"
#     params = {
#         "latitude": lat,
#         "longitude": lon,
#         "start_date": start_date,
#         "end_date": end_date,
#         "hourly": ",".join([
#             "rain",
#             "precipitation",
#             "temperature_2m",
#             "relative_humidity_2m",
#             "dew_point_2m",
#             "surface_pressure",
#             "wind_speed_10m",
#             "wind_direction_10m",
#             "cloud_cover_low",
#             "cloud_cover_mid",
#             "vapour_pressure_deficit",
#         ]),
#         "timezone": "auto",
#     }

#     response = requests.get(url, params=params, timeout=30)
#     response.raise_for_status()
#     data = response.json()

#     hourly = data["hourly"]

#     df = pd.DataFrame({
#         "time": hourly["time"],
#         "rain": hourly["rain"],
#         "precipitation_local": hourly["precipitation"],
#         "temperature_2m_local": hourly["temperature_2m"],
#         "relative_humidity_2m_local": hourly["relative_humidity_2m"],
#         "dew_point_2m_local": hourly["dew_point_2m"],
#         "surface_pressure_local": hourly["surface_pressure"],
#         "wind_speed_10m_local": hourly["wind_speed_10m"],
#         "wind_direction_10m_local": hourly["wind_direction_10m"],
#         "cloud_cover_low_local": hourly["cloud_cover_low"],
#         "cloud_cover_mid_local": hourly["cloud_cover_mid"],
#         "vapour_pressure_deficit_local": hourly["vapour_pressure_deficit"],
#     })

#     df["time"] = pd.to_datetime(df["time"])
#     return df


# def make_sequences(df, sequence_length=3):
#     """
#     Returns:
#       X_all: shape [n_samples, sequence_length, n_features]
#       latest_sequence: shape [1, sequence_length, n_features]
#       latest_times: timestamps for the latest sequence
#     """
#     feature_df = df[FEATURE_COLUMNS].copy()

#     X_all = []
#     time_windows = []

#     for i in range(sequence_length, len(feature_df) + 1):
#         seq = feature_df.iloc[i-sequence_length:i].values
#         X_all.append(seq)
#         time_windows.append(df["time"].iloc[i-sequence_length:i].tolist())

#     if len(X_all) == 0:
#         return None, None, None

#     X_all = np.array(X_all, dtype=np.float32)
#     latest_sequence = X_all[-1:,:,:]
#     latest_times = time_windows[-1]

#     return X_all, latest_sequence, latest_times


# def show_predict():
#     st.title("Historical Weather Data + Prediction Input")

#     city = st.selectbox("Choose a city", list(CITIES.keys()))

#     # choose a range that gives you enough history
#     start_date = st.date_input("Start date", value=pd.to_datetime("2024-10-01"))
#     end_date = st.date_input("End date", value=pd.to_datetime("2024-10-07"))

#     if st.button("Download historical data"):
#         with st.spinner("Downloading historical data..."):
#             df = get_historical_weather_data(
#                 city=city,
#                 start_date=str(start_date),
#                 end_date=str(end_date)
#             )

#         st.success("Historical data loaded.")

#         # show only the columns you want in the app
#         display_df = df[["time"] + FEATURE_COLUMNS].copy()
#         st.subheader("Historical weather table")
#         st.dataframe(display_df, use_container_width=True)

#         # build sequence length = 3
#         X_all, latest_sequence, latest_times = make_sequences(df, sequence_length=3)

#         if latest_sequence is None:
#             st.error("Not enough rows to create a sequence of length 3.")
#             return

#         st.subheader("Latest 3-step input sequence")
#         latest_seq_df = df[df["time"].isin(latest_times)][["time"] + FEATURE_COLUMNS].copy()
#         st.dataframe(latest_seq_df, use_container_width=True)

#         st.write("Model input shape:", latest_sequence.shape)

        # Example:
        # prediction = model.predict(latest_sequence)
        # st.write("Prediction:", prediction)



# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////














































# ======================================  STREAMLIT LAYOUT  ==========================================

    # with st.container(border=True):
    #     selected_city = st.selectbox("Select a city:", list(CITIES.keys()))

    # st.divider() 

    # Fetch and transform data
    # weather_data = get_weather_data(selected_city)
    # df_weather = transform_data(weather_data)
    # df_weather = clean_dataFrame(df_weather)
    # df_display = df_weather.copy()
    # df_weather = preprocess_data(df_weather)

    # # Display DataFrame
    # if df_display is not None:
    #     st.write("### Weather Data for", selected_city)
    #     st.dataframe(df_display)  # Display as an interactive table
    # else:
    #     st.error("Failed to fetch weather data. Please try again.")


    # with st.container():
    #     st.write(" OKOKOKOK")       
    # st.divider() 


    # # Prediction Button
    # if df_weather is not None:
    #     if st.button("Predict Weather"):
    #         with st.spinner("Predicting weather... 🌤️"):
    #             # Extract only the necessary features for the model
    #             input_features = df_weather.iloc[-1].values.reshape(1, -1)  # Last row

    #             # Run prediction
    #             prediction = predict_weather(input_features)

    #         # Display the prediction in a metric box
    #         st.metric(
    #             label="🌡 Predicted Temperature (°C)",
    #             value=f"{prediction:.2f}"
            # )

