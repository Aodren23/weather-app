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
from sklearn.preprocessing import StandardScaler # Import StandardScaler

def show_predict():

    CITIES = {
        "Brazzaville": {"latitude": -4.2634, "longitude": 15.2429},
        "Pointe-Noire": {"latitude": -4.7692, "longitude": 11.8664},
        "Dolisie": {"latitude": -4.1991, "longitude": 12.6675}
    }

    # Function to fetch weather data
    def get_weather_data(city):
        lat, lon = CITIES[city]["latitude"], CITIES[city]["longitude"]

        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,rain,"
            f"pressure_msl,surface_pressure,vapour_pressure_deficit,"
            f"wind_speed_10m,wind_direction_10m,wind_gusts_10m"
            f"&timezone=auto&past_days=5&forecast_days=1"
        )

        response = requests.get(url)
        if response.status_code == 200:
            return response.json()["hourly"]  # Extract relevant weather data
        else:
            return None

    
    # Convert dictionary to Pandas DataFrame
    def transform_data(weather_data):
        if weather_data is None:
            return None
        
        # Convert dictionary to DataFrame
        df = pd.DataFrame(weather_data)

        # Convert 'time' column to datetime format
        df['time'] = pd.to_datetime(df['time'], errors='coerce')

        # Convert time column to datetime
        df['time'] = pd.to_datetime(df['time'])
        df['time_seconds'] = df['time'].map(pd.Timestamp.timestamp)
        
        # Define time constants
        day = 24 * 60 * 60
        year = 365.2425 * day
        
        # Add time-based features
        df['month'] = df['time'].dt.month
        df['quarter'] = df['time'].dt.quarter
        df['day_of_year'] = df['time'].dt.dayofyear
        
        df['Day sin'] = np.sin(df['time_seconds'] * (2 * np.pi / day))
        df['Day cos'] = np.cos(df['time_seconds'] * (2 * np.pi / day))
        
        df['sin_day_of_year'] = np.sin(2 * np.pi * df['time_seconds'] / year)
        df['cos_day_of_year'] = np.cos(2 * np.pi * df['time_seconds'] / year)
        
        # Add lag features
        df['PRCP_lag1'] = df['rain'].shift(1)
        df['PRCP_lag7'] = df['rain'].shift(7)
        df['PRCP_rolling_mean_7'] = df['rain'].rolling(window=7).mean()
        df['PRCP_rolling_mean_30'] = df['rain'].rolling(window=30).mean()
        
        # Drop NaN values resulting from rolling calculations
        df = df.dropna()
        
        # Extract wind speed and direction
        wv = df.pop('wind_speed_10m')
        wd_rad = df.pop('wind_direction_10m') * np.pi / 180
        
        # Compute wind vector components
        df['Wx'] = wv * np.cos(wd_rad)
        df['Wy'] = wv * np.sin(wd_rad)
   
        return df

    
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


    def preprocess_data(df):
        Xu = df.drop(columns=['rain (mm)'])  # Features
        y = df['rain (mm)']  # Target

        # Normalize features
        scaler = StandardScaler()
        X = scaler.fit_transform(Xu)

        # prompt: do a normal split  into 80, 20 for time series LSTM without making sequences

# Assuming X and y are your features and target variable respectively
# X and y should not be sequences at this point

        # X_new = np.array([temp, humidity, pressure]).T  # Shape (10, 3)

        # X_new = np.expand_dims(X_new, axis=0)  # Shape (1, 10, 3) for batch
        # return X_new



        # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False) # Important: shuffle=False for time series


        return X, y, 


# # ///////////////////////////////////////////////////////////////////////////////////////////
#     # Function to make a prediction using the deep learning model
#     def predict_weather(input_data):
#         prediction = model.predict(input_data)
#         return prediction[0][0]  # Assuming the model predicts a single output like temperature

    # ////////////////////////////////LAYOUT////////////////////////////////

    with st.container(border=True):
        selected_city = st.selectbox("Select a city:", list(CITIES.keys()))

    st.divider() 

    # Fetch and transform data
    weather_data = get_weather_data(selected_city)
    df_weather = transform_data(weather_data)
    df_weather = clean_dataFrame(df_weather)









    # if 'Dataset' not in st.session_state:
    #     st.session_state.Dataset = df_weather


















    # Display DataFrame
    if df_weather is not None:
        st.write("### Weather Data for", selected_city)
        st.dataframe(df_weather)  # Display as an interactive table
    else:
        st.error("Failed to fetch weather data. Please try again.")


    with st.container():
        st.write(" ")       
    st.divider() 


    # Prediction Button
    if df_weather is not None:
        if st.button("🔮 Predict Weather"):
            # Extract only the necessary features for the model
            input_features = df_weather.iloc[-1].values.reshape(1, -1)  # Get last row as input
            prediction = predict_weather(input_features)

            # Display the prediction result
            st.success(f"🌡 Predicted Temperature: {prediction} °C")


# //////////////////////////////////////////////////////////////////////////////////////

def preprocess_data(weather_data):
    # Extract hourly temperature, humidity, and pressure
    temp = weather_data["hourly"]["temperature_2m"][:10]  # Last 10 time steps
    humidity = weather_data["hourly"]["humidity"][:10]
    pressure = weather_data["hourly"]["pressure_msl"][:10]

    # Convert to NumPy array and reshape
    X_new = np.array([temp, humidity, pressure]).T  # Shape (10, 3)
    X_new = np.expand_dims(X_new, axis=0)  # Shape (1, 10, 3) for batch
    return X_new


def predict_weather():
    weather_data = fetch_weather()
    if weather_data:
        X_new = preprocess_data(weather_data)
        prediction = model.predict(X_new)
        return prediction[0][0]  # Assuming a single output (next temp)
    return None





    with st.container():
        st.write(" vgcvtyctctyv")       
    st.divider() 






























    with st.container(border=True):
        col1, col2, col3 = st.columns(3, vertical_alignment="center")
        with col1:
            # st.subheader("Brazzaville")
            with st.container():
                st.write(" ")
        with col2:
            # st.subheader("Pointe-Noire")
            with st.container(border=True):
                st.metric(label="💨 Wind Speed", value=f"{weather_data['wind_speed_10m']} km/h")

                # st.metric(
                #         label="Current temperature",
                #         value= "10",
                #         # delta= delta
                #     )  
        with col3:
            # st.subheader("Dolisie")
            with st.container(border=True):
                st.metric(label="🌧 Rain", value=f"{weather_data['rain']} mm")

                # st.metric(
                #         label="Current temperature",
                #         value= "10",
                #         # delta= delta
                #     )    


    st.divider() 



















# #     from sklearn.ensemble import RandomForestRegressor
# # import pickle
# # import numpy as np

# X_train = np.random.rand(100, 3) * 100  # Example data
# y_train = X_train[:, 0] * 2 + X_train[:, 1] * 3 + np.random.rand(100) * 10  # Simple formula

# model = RandomForestRegressor()
# model.fit(X_train, y_train)

# with open("model.pkl", "wb") as file:
#     pickle.dump(model, file)


    
