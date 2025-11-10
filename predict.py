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
      
       
# import streamlit as st
# import pandas as pd
# import numpy as np
# import requests
# import pickle
# from datetime import datetime, timedelta, timezone
# from sklearn.preprocessing import StandardScaler # Import StandardScaler

# def show_predict():

#     CITIES = {
#         "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
#         "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
#         "Dolisie": {"latitude": -4.1991, "longitude": 12.6675}
#     }

#     # Function to fetch weather data
#     def get_weather_data(city):
#         lat, lon = CITIES[city]["latitude"], CITIES[city]["longitude"]

#         url = (
#             f"https://api.open-meteo.com/v1/forecast?"
#             f"latitude={lat}&longitude={lon}"
#             f"&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,rain,"
#             f"pressure_msl,surface_pressure,vapour_pressure_deficit,"
#             f"wind_speed_10m,wind_direction_10m,wind_gusts_10m"
#             f"&timezone=auto&past_days=5&forecast_days=1"
#         )

#         response = requests.get(url)
#         if response.status_code == 200:
#             return response.json()["hourly"]  # Extract relevant weather data
#         else:
#             return None

    
#     # Convert dictionary to Pandas DataFrame
#     def transform_data(weather_data):
#         if weather_data is None:
#             return None
        
#         # Convert dictionary to DataFrame
#         df = pd.DataFrame(weather_data)

#         # Convert 'time' column to datetime format
#         df['time'] = pd.to_datetime(df['time'], errors='coerce')

#         # Convert time column to datetime
#         df['time'] = pd.to_datetime(df['time'])
#         df['time_seconds'] = df['time'].map(pd.Timestamp.timestamp)
        
#         # Define time constants
#         day = 24 * 60 * 60
#         year = 365.2425 * day
        
#         # Add time-based features
#         df['month'] = df['time'].dt.month
#         df['quarter'] = df['time'].dt.quarter
#         df['day_of_year'] = df['time'].dt.dayofyear
        
#         df['Day sin'] = np.sin(df['time_seconds'] * (2 * np.pi / day))
#         df['Day cos'] = np.cos(df['time_seconds'] * (2 * np.pi / day))
        
#         df['sin_day_of_year'] = np.sin(2 * np.pi * df['time_seconds'] / year)
#         df['cos_day_of_year'] = np.cos(2 * np.pi * df['time_seconds'] / year)
        
#         # Add lag features
#         df['PRCP_lag1'] = df['rain'].shift(1)
#         df['PRCP_lag7'] = df['rain'].shift(7)
#         df['PRCP_rolling_mean_7'] = df['rain'].rolling(window=7).mean()
#         df['PRCP_rolling_mean_30'] = df['rain'].rolling(window=30).mean()
        
#         # Drop NaN values resulting from rolling calculations
#         df = df.dropna()
        
#         # Extract wind speed and direction
#         wv = df.pop('wind_speed_10m')
#         wd_rad = df.pop('wind_direction_10m') * np.pi / 180
        
#         # Compute wind vector components
#         df['Wx'] = wv * np.cos(wd_rad)
#         df['Wy'] = wv * np.sin(wd_rad)
   
#         return df

    
#     # Cut undesired values
#     def clean_dataFrame(df):

#         # Define Brazzaville timezone (UTC+1)
#         brazzaville_tz = timezone(timedelta(hours=1))

#         # Get current time in Brazzaville
#         current_time = datetime.now(brazzaville_tz)

#         # Extract hour and minutes
#         hour = current_time.hour
#         minutes = current_time.minute

#         # Round up if minutes are 30 or more
#         if minutes >= 30:
#             hour += 1

#         # Create a new datetime with rounded time
#         # rounded_time = datetime(current_time.year, current_time.month, current_time.day, hour, 0, 0, tzinfo=brazzaville_tz)
#         rounded_time = datetime(current_time.year, current_time.month, current_time.day, hour, 0, 0)

#         df_cleaned = df[df['time'] <= rounded_time]

#         return df_cleaned


#     def preprocess_data(df):
#         Xu = df.drop(columns=['rain (mm)'])  # Features
#         y = df['rain (mm)']  # Target

#         # Normalize features
#         scaler = StandardScaler()
#         X = scaler.fit_transform(Xu)

#         # prompt: do a normal split  into 80, 20 for time series LSTM without making sequences

# # Assuming X and y are your features and target variable respectively
# # X and y should not be sequences at this point

#         # X_new = np.array([temp, humidity, pressure]).T  # Shape (10, 3)

#         # X_new = np.expand_dims(X_new, axis=0)  # Shape (1, 10, 3) for batch
#         # return X_new



#         # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False) # Important: shuffle=False for time series


#         return X, y, 


# # # ///////////////////////////////////////////////////////////////////////////////////////////
# #     # Function to make a prediction using the deep learning model
# #     def predict_weather(input_data):
# #         prediction = model.predict(input_data)
# #         return prediction[0][0]  # Assuming the model predicts a single output like temperature

#     # ////////////////////////////////LAYOUT////////////////////////////////

#     with st.container(border=True):
#         selected_city = st.selectbox("Select a city:", list(CITIES.keys()))

#     st.divider() 

#     # Fetch and transform data
#     weather_data = get_weather_data(selected_city)
#     df_weather = transform_data(weather_data)
#     df_weather = clean_dataFrame(df_weather)









#     # if 'Dataset' not in st.session_state:
#     #     st.session_state.Dataset = df_weather


















#     # Display DataFrame
#     if df_weather is not None:
#         st.write("### Weather Data for", selected_city)
#         st.dataframe(df_weather)  # Display as an interactive table
#     else:
#         st.error("Failed to fetch weather data. Please try again.")


#     with st.container():
#         st.write(" ")       
#     st.divider() 


#     # Prediction Button
#     if df_weather is not None:
#         if st.button("🔮 Predict Weather"):
#             # Extract only the necessary features for the model
#             input_features = df_weather.iloc[-1].values.reshape(1, -1)  # Get last row as input
#             prediction = predict_weather(input_features)

#             # Display the prediction result
#             st.success(f"🌡 Predicted Temperature: {prediction} °C")


# # //////////////////////////////////////////////////////////////////////////////////////

# def preprocess_data(weather_data):
#     # Extract hourly temperature, humidity, and pressure
#     temp = weather_data["hourly"]["temperature_2m"][:10]  # Last 10 time steps
#     humidity = weather_data["hourly"]["humidity"][:10]
#     pressure = weather_data["hourly"]["pressure_msl"][:10]

#     # Convert to NumPy array and reshape
#     X_new = np.array([temp, humidity, pressure]).T  # Shape (10, 3)
#     X_new = np.expand_dims(X_new, axis=0)  # Shape (1, 10, 3) for batch
#     return X_new


# def predict_weather():
#     weather_data = fetch_weather()
#     if weather_data:
#         X_new = preprocess_data(weather_data)
#         prediction = model.predict(X_new)
#         return prediction[0][0]  # Assuming a single output (next temp)
#     return None





#     with st.container():
#         st.write(" vgcvtyctctyv")       
#     st.divider() 






























#     with st.container(border=True):
#         col1, col2, col3 = st.columns(3, vertical_alignment="center")
#         with col1:
#             # st.subheader("Brazzaville")
#             with st.container():
#                 st.write(" ")
#         with col2:
#             # st.subheader("Pointe-Noire")
#             with st.container(border=True):
#                 st.metric(label="💨 Wind Speed", value=f"{weather_data['wind_speed_10m']} km/h")

#                 # st.metric(
#                 #         label="Current temperature",
#                 #         value= "10",
#                 #         # delta= delta
#                 #     )  
#         with col3:
#             # st.subheader("Dolisie")
#             with st.container(border=True):
#                 st.metric(label="🌧 Rain", value=f"{weather_data['rain']} mm")

#                 # st.metric(
#                 #         label="Current temperature",
#                 #         value= "10",
#                 #         # delta= delta
#                 #     )    


#     st.divider() 



















# # #     from sklearn.ensemble import RandomForestRegressor
# # # import pickle
# # # import numpy as np

# # X_train = np.random.rand(100, 3) * 100  # Example data
# # y_train = X_train[:, 0] * 2 + X_train[:, 1] * 3 + np.random.rand(100) * 10  # Simple formula

# # model = RandomForestRegressor()
# # model.fit(X_train, y_train)

# # with open("model.pkl", "wb") as file:
# #     pickle.dump(model, file)


    
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# ///////////////////////////////////////////////////////////////////////////////////////////
# /////////////////////                     Essai                  //////////////////////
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
from sklearn.preprocessing import StandardScaler # Import StandardScaler

import torch
import torch.nn as nn

import os
import joblib


def show_predict():

    CITIES = {
        "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
        "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
        "Dolisie": {"latitude": -4.1991, "longitude": 12.6675}
    }


# /////////////////////////////////////  FETCH DATA //////////////////////////////////////////////////////

    # Function to fetch weather data
    # --------------------------------------------------------

    def get_weather_data(city):
        lat, lon = CITIES[city]["latitude"], CITIES[city]["longitude"]

        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,relative_humidity_2m,rain,"
            f"pressure_msl,vapour_pressure_deficit,"
            f"wind_speed_10m,wind_direction_10m"
            f"&timezone=auto&past_days=5&forecast_days=1"
        )

        response = requests.get(url)
        if response.status_code == 200:
            return response.json()["hourly"]  # Extract relevant weather data
        else:
            return None
# /////////////////////////////////////  FETCH DATA //////////////////////////////////////////////////////


# /////////////////////////////////////  TRANSFORM DATA //////////////////////////////////////////////////////

    # Convert dictionary to Pandas DataFrame
    # --------------------------------------------------------

    def transform_data(weather_data):
        if weather_data is None:
            return None
          
        # Convert dictionary to DataFrame
        # ------------------------------
        df = pd.DataFrame(weather_data)

        df = df.rename(columns={
            'temperature_2m': 'temp_2m',
            'relative_humidity_2m': 'rh_2m',
            'surface_pressure': 'pressure_surface',
            'vapour_pressure_deficit': 'vpd',
            'wind_speed_10m': 'wind_speed_10m',
            'wind_direction_10m': 'wind_dir_10m',
        })

        # Convert 'time' column to datetime format
        # ------------------------------
        df['time'] = pd.to_datetime(df['time'], errors='coerce')

        # Time-based features
        # -------------------
        day = 24 * 60 * 60
        year = 365.2425 * day
        df["time_day_sin"] = np.sin(df["time"].map(pd.Timestamp.timestamp) * (2 * np.pi / day))
        df["time_day_cos"] = np.cos(df["time"].map(pd.Timestamp.timestamp) * (2 * np.pi / day))
        df["time_year_sin"] = np.sin(2 * np.pi * df["time"].map(pd.Timestamp.timestamp) / year)
        df["time_year_cos"] = np.cos(2 * np.pi * df["time"].map(pd.Timestamp.timestamp) / year)

        # Wind preprocessing
        # -------------------
        if 'wind_speed_10m' in df.columns and 'wind_dir_10m' in df.columns:
            wv = df.pop('wind_speed_10m') / 3.6  # Convert km/h to m/s
            wd_rad = df.pop('wind_dir_10m') * np.pi / 180
            df['wind_x_10m'] = wv * np.cos(wd_rad)
            df['wind_y_10m'] = wv * np.sin(wd_rad)

        # Lag features for rain
        # -------------------
        lags = [1, 2, 3, 24]
        for lag in lags:
            df[f"rain_lag{lag}h"] = df["rain"].shift(lag)

        # Rolling features for rain
        # -------------------
        rolling_configs = [
            ("rain", 3, "mean"),
            ("rain", 6, "mean"),
            ("rain", 6, "std"),
            ("rain", 24, "mean")
        ]
        for col, window, stat in rolling_configs:
            df[f"{col}_roll{window}h_{stat}"] = df[col].shift(1).rolling(window=window, min_periods=1).agg(stat).fillna(0.0)

        # Binary feature
        # -------------------
        df["rain_binary_lag1h"] = (df["rain_lag1h"] > 0.1).astype(int)
      
        # Feature configurations
        # -------------------
        feature_configs = {
            'rh_2m': {'lags': [1, 2, 3], 'rolling': [(3, 'mean'), (6, 'mean'), (6, 'std')]},
            'temp_2m': {'lags': [1, 2, 3], 'rolling': [(3, 'mean'), (6, 'mean'), (6, 'std')]},
            'pressure_msl': {'lags': [1, 3], 'rolling': [(3, 'mean'), (6, 'mean'), (6, 'std')]},
            'vpd': {'lags': [1], 'rolling': [(3, 'mean')]},
            # 'wind_x_10m': {'lags': [1, 3], 'rolling': [(3, 'mean'), (6, 'mean')]},
            # 'wind_y_10m': {'lags': [1, 3], 'rolling': [(3, 'mean'), (6, 'mean')]}
        }

        # Create lag and rolling features
        # -------------------
        for col, config in feature_configs.items():
            if col in df.columns:
                for lag in config.get('lags', []):
                    df[f'{col}_lag{lag}h'] = df[col].shift(lag)
                for window, stat in config.get('rolling', []):
                    df[f'{col}_roll{window}h_{stat}'] = df[col].shift(1).rolling(window=window, min_periods=1).agg(stat).fillna(0.0)

        # Drop NaNs
        # -------------------
        df = df.dropna().reset_index(drop=True)
        print(df.shape)

        # Drop each unwanted column
        # -------------------
        df = df.drop('rain_lag2h', axis=1)
        df = df.drop('rain_lag3h', axis=1)
        df = df.drop('rain_lag24h', axis=1)
        df = df.drop('rain_roll3h_mean', axis=1)
        df = df.drop('rain_roll6h_mean', axis=1)
        df = df.drop('rain_roll24h_mean', axis=1)
        df = df.drop('rh_2m_lag1h', axis=1)
        df = df.drop('rh_2m_lag2h', axis=1)
        df = df.drop('rh_2m_lag3h', axis=1)
        df = df.drop('rh_2m_roll3h_mean', axis=1)
        df = df.drop('rh_2m_roll6h_mean', axis=1)
        df = df.drop('rh_2m_roll6h_std', axis=1)
        df = df.drop('temp_2m_lag2h', axis=1)
        df = df.drop('temp_2m_roll3h_mean', axis=1)
        df = df.drop('temp_2m_roll6h_std', axis=1)
        df = df.drop('pressure_msl_lag1h', axis=1)
        df = df.drop('pressure_msl_lag3h', axis=1)
        df = df.drop('pressure_msl_roll3h_mean', axis=1)
        df = df.drop('pressure_msl_roll6h_mean', axis=1)
        df = df.drop('pressure_msl_roll6h_std', axis=1)
        df = df.drop('vpd_roll3h_mean', axis=1)
        print(df.shape)

        return df
# /////////////////////////////////////  TRANSFORM DATA //////////////////////////////////////////////////////


# //////////////////////////////////////        CLEAN DATAFRAME       /////////////////////////////////////////////////////
    # Cut undesired values
    def clean_dataFrame(df):

        # Define Brazzaville timezone (UTC+1)
        brazzaville_tz = timezone(timedelta(hours=1))

        # Get current time in Brazzaville
        current_time = datetime.now(brazzaville_tz)

        # Extract hour and minutes
        hour = current_time.hour
        minutes = current_time.minute

        # Round up if minutes are 30 or more
        if minutes >= 30:
            hour += 1

        # Create a new datetime with rounded time
        # rounded_time = datetime(current_time.year, current_time.month, current_time.day, hour, 0, 0, tzinfo=brazzaville_tz)
        rounded_time = datetime(current_time.year, current_time.month, current_time.day, hour, 0, 0)

        df_cleaned = df[df['time'] <= rounded_time]

        return df_cleaned
# //////////////////////////////////////        CLEAN DATAFRAME       /////////////////////////////////////////////////////


# ///////////////////////////////////////////////////////////////////////////////////////////
    def preprocess_data(df):
        Xu = df.drop(columns=['rain (mm)'])  # Features
        y = df['rain (mm)']  # Target

        # Normalize features
        scaler = StandardScaler()
        X = scaler.fit_transform(Xu)


        return X, y, 
# ///////////////////////////////////////////////////////////////////////////////////////////





    # Paths (relative to this script)
    # -----------------------------
    BASE_DIR = os.path.dirname(__file__)
    MODELS_DIR = os.path.join(BASE_DIR, "models")

    cls_path = os.path.join(MODELS_DIR, "lstm_classifier.pth")
    # reg_path = os.path.join(MODELS_DIR, "linear_regression_head.pth")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    best_params_path = os.path.join(MODELS_DIR, "lstm_classifier.pth")

    # Define Models
    # -----------------------------
    class LSTMClassifier(nn.Module):
        def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, (hn, cn) = self.lstm(x)
            last_hidden = out[:, -1, :]
            out = self.dropout(last_hidden)
            out = self.fc(out)
            return out, last_hidden


    class LinearRegressionHead(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.fc = nn.Linear(input_dim, 1)
        def forward(self, x):
            return self.fc(x)

    # Load Models
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best_params = {"hidden_size": 64, "num_layers": 2, "dropout": 0.2, "seq_len": 24}
    NUM_FEATURES = 19  # adjust for your city dataframe

    cls_model = LSTMClassifier(NUM_FEATURES, best_params["hidden_size"], best_params["num_layers"], best_params["dropout"])
    cls_model.load_state_dict(torch.load(cls_path, map_location=device))
    cls_model.to(device)
    cls_model.eval()

    # reg_model = LinearRegressionHead(best_params["hidden_size"])
    # reg_model.load_state_dict(torch.load(reg_path, map_location=device))
    # reg_model.to(device)
    # reg_model.eval()

    # Load Scaler
    # -----------------------------
    scaler = joblib.load(scaler_path)

    # Threshold (from training)
    best_threshold = 0.47































# # /////////////////////////////////////  LOAD MODELS //////////////////////////////////////////////////////

#     # LSTM Classifier Definition
#     # --------------------------------------------------------
#     class LSTMClassifier(nn.Module):
#         def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
#             super().__init__()
#             self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
#             self.dropout = nn.Dropout(dropout)
#             self.fc = nn.Linear(hidden_size, 1)

#         def forward(self, x):
#             out, (hn, cn) = self.lstm(x)
#             last_hidden = out[:, -1, :]
#             out = self.dropout(last_hidden)
#             out = self.fc(out)
#             return out, last_hidden

#     # Regression Head (Linear)
#     # --------------------------------------------------------
#     class LinearRegressionHead(nn.Module):
#         def __init__(self, input_dim):
#             super().__init__()
#             self.fc = nn.Linear(input_dim, 1)
#         def forward(self, x):
#             return self.fc(x)

#     # Scaler
#     # --------------------------------------------------------
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # Load LSTM classifier
#     # --------------------------------------------------------
#     best_params = {"hidden_size": 64, "num_layers": 2, "dropout": 0.2, "seq_len": 24}
#     seq_len = best_params["seq_len"]
#     NUM_FEATURES = 10  # set this to the number of features in your city dataframe

#     cls_model = LSTMClassifier(
#         input_size=NUM_FEATURES,
#         hidden_size=best_params["hidden_size"],
#         num_layers=best_params["num_layers"],
#         dropout=best_params["dropout"]
#     )
#     # cls_model.load_state_dict(torch.load("lstm_classifier.pth", map_location=device))
#     # cls_model.to(device)
#     # cls_model.eval()

#     # Load regression head
#     reg_model = LinearRegressionHead(input_dim=best_params["hidden_size"])
#     # reg_model.load_state_dict(torch.load("linear_regression_head.pth", map_location=device))
#     reg_model.to(device)
#     reg_model.eval()

#     # Load scaler (must match training)
#     scaler = StandardScaler()  # replace with your fitted scaler if you saved it

#     # Set threshold (from training)
#     best_threshold = 0.47  # Replace with your actual threshold
# # ///////////////////////////////////////////////////////////////////////////////////////////


# ////////////////////////////////      LAYOUT      ////////////////////////////////

    with st.container(border=True):
        selected_city = st.selectbox("Select a city:", list(CITIES.keys()))

    st.divider() 

    # Fetch and transform data
    weather_data = get_weather_data(selected_city)
    df_weather = transform_data(weather_data)
    df_weather = clean_dataFrame(df_weather)

    # Display DataFrame
    if df_weather is not None:
        st.write("### Weather Data for", selected_city)
        st.dataframe(df_weather)  # Display as an interactive table
    else:
        st.error("Failed to fetch weather data. Please try again.")


    # with st.container():
    #     st.write(" OKOKOKOK")       
    st.divider() 


    # Prediction Button
    if df_weather is not None:
        if st.button("Predict Weather"):
            # Extract only the necessary features for the model
            input_features = df_weather.iloc[-1].values.reshape(1, -1)  # Get last row as input
            prediction = predict_weather(input_features)

            # Display the prediction result
            st.success(f"🌡 Predicted Temperature: {prediction} °C")





# # ///////////////////////////////////////////////////////////////////////////////////////////
#     # Function to make a prediction using the deep learning model
#     def predict_weather(input_data):
#         prediction = model.predict(input_data)
#         return prediction[0][0]  # Assuming the model predicts a single output like temperature



# //////////////////////////////////////////////////////////////////////////////////////

# def preprocess_data(weather_data):
#     # Extract hourly temperature, humidity, and pressure
#     temp = weather_data["hourly"]["temperature_2m"][:10]  # Last 10 time steps
#     humidity = weather_data["hourly"]["humidity"][:10]
#     pressure = weather_data["hourly"]["pressure_msl"][:10]

#     # Convert to NumPy array and reshape
#     X_new = np.array([temp, humidity, pressure]).T  # Shape (10, 3)
#     X_new = np.expand_dims(X_new, axis=0)  # Shape (1, 10, 3) for batch
#     return X_new


# def predict_weather():
#     weather_data = fetch_weather()
#     if weather_data:
#         X_new = preprocess_data(weather_data)
#         prediction = model.predict(X_new)
#         return prediction[0][0]  # Assuming a single output (next temp)
#     return None





    # with st.container():
    #     st.write(" vgcvtyctctyv")       
    # st.divider() 









# =============================
# 4️⃣ Streamlit UI
# =============================
# st.title("🌧️ Rain Forecast")

# city_selected = st.selectbox("Select City", ["Brazzaville", "Pointe-Noire", "Dolisie"])

# Assume you already have city_df generated with last `seq_len` hours
# city_df should include all features used in training
# Example:
# city_df = get_city_data(city_selected)  # your function to fetch Open-Meteo data

# if city_selected:
#     st.subheader(f"Recent weather data for {city_selected}")
#     st.dataframe(city_df)

#     # =============================
#     # 5️⃣ Preprocess input
#     # =============================
#     X = city_df.values[-seq_len:]  # last seq_len rows
#     X_scaled = scaler.transform(X)
#     X_seq = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0).to(device)  # shape: [1, seq_len, features]

#     # =============================
#     # 6️⃣ LSTM Prediction
#     # =============================
#     with torch.no_grad():
#         logits, embeddings = cls_model(X_seq)
#         prob = torch.sigmoid(logits).cpu().numpy().flatten()[0]

#     pred_class = 1 if prob >= best_threshold else 0

#     # =============================
#     # 7️⃣ Regression Prediction
#     # =============================
#     with torch.no_grad():
#         rain_mm = reg_model(embeddings).cpu().numpy().flatten()[0]

#     # =============================
#     # 8️⃣ Weighted Forecast
#     # =============================
#     rain_forecast_weighted = prob * rain_mm

#     # =============================
#     # 9️⃣ Display Results
#     # =============================
#     st.write(f"Rain Probability: **{prob:.2f}**")
#     st.write(f"Predicted Class: **{'🌧️ Rain' if pred_class == 1 else '☀️ No Rain'}**")
#     st.write(f"Predicted Rain Amount: **{rain_mm:.2f} mm**")
#     st.write(f"Weighted Rain Forecast: **{rain_forecast_weighted:.2f} mm**")
























    # with st.container(border=True):
    #     col1, col2, col3 = st.columns(3, vertical_alignment="center")
    #     with col1:
    #         # st.subheader("Brazzaville")
    #         with st.container():
    #             st.write(" ")
    #     with col2:
    #         # st.subheader("Pointe-Noire")
    #         with st.container(border=True):
    #             st.metric(label="💨 Wind Speed", value=f"{weather_data['wind_speed_10m']} km/h")

    #             # st.metric(
    #             #         label="Current temperature",
    #             #         value= "10",
    #             #         # delta= delta
    #             #     )  
    #     with col3:
    #         # st.subheader("Dolisie")
    #         with st.container(border=True):
    #             st.metric(label="🌧 Rain", value=f"{weather_data['rain']} mm")

    #             # st.metric(
    #             #         label="Current temperature",
    #             #         value= "10",
    #             #         # delta= delta
    #             #     )    


    # st.divider() 



















# #     from sklearn.ensemble import RandomForestRegressor
# # import pickle
# # import numpy as np

# X_train = np.random.rand(100, 3) * 100  # Example data
# y_train = X_train[:, 0] * 2 + X_train[:, 1] * 3 + np.random.rand(100) * 10  # Simple formula

# model = RandomForestRegressor()
# model.fit(X_train, y_train)

# with open("model.pkl", "wb") as file:
#     pickle.dump(model, file)