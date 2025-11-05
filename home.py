import streamlit as st
import streamlit.components.v1 as components
import pandas as pd

import datetime

import openmeteo_requests
import requests_cache
from retry_requests import retry


def show_home():

    # Title
    with st.container():
        st.title("Deuterium")

    # Setup the Open-Meteo API client with cache and retry on error
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    # Make sure all required weather variables are listed here
    # The order of variables in hourly or daily is important to assign them correctly below
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": -4.26,
        "longitude": 15.28,
        "current": ["temperature_2m", "is_day", "rain"],
        "hourly": "temperature_2m",
        "timezone": "auto"
    }
    responses = openmeteo.weather_api(url, params=params)

    # Process first location. Add a for-loop for multiple locations or weather models
    response = responses[0]
    print(f"Coordinates {response.Latitude()}°N {response.Longitude()}°E")
    print(f"Elevation {response.Elevation()} m asl")
    print(f"Timezone {response.Timezone()} {response.TimezoneAbbreviation()}")
    print(f"Timezone difference to GMT+0 {response.UtcOffsetSeconds()} s")

    # Current values. The order of variables needs to be the same as requested.
    current = response.Current()

    current_temperature = current.Variables(0).Value()

    current_is_day = current.Variables(1).Value()

    current_rain = current.Variables(2).Value()

    

    # print(f"Current time {current.Time()}")

    # print(f"Current temperature_2m {current_temperature_2m}")
    # print(f"Current is_day {current_is_day}")
    # print(f"Current rain {current_rain}")
    # Process hourly data. The order of variables needs to be the same as requested.
    hourly = response.Hourly()
    hourly_temperature = hourly.Variables(0).ValuesAsNumpy()

    hourly_data = {"date": pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"
    )}

    hourly_data["temperature"] = hourly_temperature

    hourly_dataframe = pd.DataFrame(data=hourly_data)
    print(hourly_dataframe)


    # Body
    with st.container(border=True):

        col1, col2 = st.columns([3, 1], vertical_alignment="center")

        animation_url = '''https://my.spline.design/rain-47b37a346f3d812f302028e764ef8ffe/'''
        

        with col1:
            # components.iframe("https://my.spline.design/rain-47b37a346f3d812f302028e764ef8ffe/", 
            # height=400)

            st.markdown(
                f"""
                <div style="pointer-events: none;">
                    <iframe src="{animation_url}" width="100%" height="500" style="border: none;">
                    </iframe>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            # st.subheader("Brazzaville")
            st.text("Brazzaville")

            with st.container(border=True):
                st.metric(
                        label="Current temperature",
                        value= f"{current_temperature:.1f}°C",
                        # delta= delta
                    )   
            st.divider()         
            st.text("🌤️ Welcome to Deuterium! ")
            st.divider()
            st.text("Stay ahead of the weather with accurate forecasts.")
            st.divider()
            st.text("Whether it's sunshine or storms, we've got you covered! ☔❄️")

    st.divider() 
    with st.container(border=True):
        col3, col4 = st.columns([1, 3], vertical_alignment="center")

        with col3:
            st.subheader("_What is Deuterium?_")

        with col4:
            st.text("Deuterium is a weather prediction web app.")

            Welcome = '''This app uses real-time weather data to predict rainfall 
                        for the next hour in major cities in the Republic of Congo you choose. 
                        Simply select a city, and with the power of AI, you'll get an estimated 
                        rainfall prediction based on current weather conditions like temperature, humidity, and pressure.

                        '''
            st.markdown(Welcome)


    with st.container(border=True):
        col5, col6 = st.columns([1, 3], vertical_alignment="center")

        with col5:
            st.subheader("_Goal?_")

        with col6:
            text1 = '''The goal of a rain prediction web app is to provide accurate and 
            timely weather forecasts to help users plan their activities, 
            stay safe, and make informed decisions. By leveraging real-time data, 
            advanced meteorological models, and user-friendly visualizations, the app aims to：'''
            text2 = '''– Enhance Preparedness  
                    – Improve Safety  
                    – Support Various Sectors '''

            st.markdown(text1)
            st.markdown(text2)


    with st.container(border=True):
        col7, col8 = st.columns([1, 3], vertical_alignment="center")

        with col7:
            st.subheader("_Get started!_")

        with col8:
            text3 = '''Start predicting rainfall now! 
            Just choose a city and click "Get Rain Prediction" to see the forecast. 🌍
            Head over to the predict page for a forcast.'''

            st.markdown(text3)
            

    # ///////////////////////////////////////////////////////////////////////////////




    # # Setup the Open-Meteo API client with cache and retry on error
    # cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    # retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    # openmeteo = openmeteo_requests.Client(session=retry_session)

    # # Make sure all required weather variables are listed here
    # # The order of variables in hourly or daily is important to assign them correctly below
    # url = "https://api.open-meteo.com/v1/forecast"
    # params = {
    #     "latitude": -4.26,
    #     "longitude": 15.28,
    #     "current": ["temperature_2m", "is_day", "rain"],
    #     "hourly": "temperature_2m",
    #     "timezone": "auto"
    # }
    # responses = openmeteo.weather_api(url, params=params)

    # # Process first location. Add a for-loop for multiple locations or weather models
    # response = responses[0]
    # print(f"Coordinates {response.Latitude()}°N {response.Longitude()}°E")
    # print(f"Elevation {response.Elevation()} m asl")
    # print(f"Timezone {response.Timezone()} {response.TimezoneAbbreviation()}")
    # print(f"Timezone difference to GMT+0 {response.UtcOffsetSeconds()} s")

    # # Current values. The order of variables needs to be the same as requested.
    # current = response.Current()

    # current_temperature_2m = current.Variables(0).Value()

    # current_is_day = current.Variables(1).Value()

    # current_rain = current.Variables(2).Value()

    

    # print(f"Current time {current.Time()}")

    # print(f"Current temperature_2m {current_temperature_2m}")
    # print(f"Current is_day {current_is_day}")
    # print(f"Current rain {current_rain}")
    # # Process hourly data. The order of variables needs to be the same as requested.
    # hourly = response.Hourly()
    # hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()

    # hourly_data = {"date": pd.date_range(
    #     start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
    #     end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
    #     freq=pd.Timedelta(seconds=hourly.Interval()),
    #     inclusive="left"
    # )}

    # hourly_data["temperature_2m"] = hourly_temperature_2m

    # hourly_dataframe = pd.DataFrame(data=hourly_data)
    # print(hourly_dataframe)




    # ///////////////////////////////////////////////////////////////////////////////



    # # Set up caching and retry session
    # cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    # retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    # openmeteo = openmeteo_requests.Client(session=retry_session)

    # # Define location
    # latitude = -4.26
    # longitude = 15.28
    # url = "https://api.open-meteo.com/v1/forecast"

    # # Get current UTC time and one hour prior
    # current_time = datetime.datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    # one_hour_prior = current_time - datetime.timedelta(hours=1)

    # # Format timestamps
    # current_time_str = current_time.strftime("%Y-%m-%dT%H:00")
    # one_hour_prior_str = one_hour_prior.strftime("%Y-%m-%dT%H:00")

    # # API request parameters
    # params = {
    #     "latitude": latitude,
    #     "longitude": longitude,
    #     "current": ["temperature_2m", "is_day", "rain"],
    #     "hourly": ["temperature_2m", "rain"],
    #     "timezone": "UTC"
    # }

    # # Fetch weather data
    # responses = openmeteo.weather_api(url, params=params)
    # response = responses[0]

    # # Extract current weather data
    # current = response.Current()
    # current_temperature = current.Variables(0).Value()
    # current_is_day = current.Variables(1).Value()
    # current_rain = current.Variables(2).Value()

    # # Extract hourly data
    # hourly = response.Hourly()
    # time_series = hourly.Time()  # List of timestamps
    # temperature_series = hourly.Variables(0).Values()  # Temperature list
    # rain_series = hourly.Variables(1).Values()  # Rain list

    # # Find index for one-hour-prior data
    # try:
    #     prior_index = time_series.index(one_hour_prior_str)
    #     prior_temperature = temperature_series[prior_index]
    #     prior_rain = rain_series[prior_index]
    # except ValueError:
    #     prior_temperature = None
    #     prior_rain = None

    # # Print results
    # print(f"Coordinates: {response.Latitude()}°N {response.Longitude()}°E")
    # print(f"Elevation: {response.Elevation()} m")
    # print(f"Timezone: {response.Timezone()} ({response.TimezoneAbbreviation()})")
    # print(f"UTC Offset: {response.UtcOffsetSeconds()} s\n")

    # print("🌡️ **Current Weather:**")
    # print(f"Temperature: {current_temperature}°C")
    # print(f"Is Daytime: {'Yes' if current_is_day else 'No'}")
    # print(f"Rain: {current_rain} mm\n")

    # print("🌡️ **Weather 1 Hour Ago:**")
    # if prior_temperature is not None:
    #     print(f"Temperature: {prior_temperature}°C")
    #     print(f"Rain: {prior_rain} mm")
    # else:
    #     print("No data available for the previous hour.")




    # ///////////////////////////////////////////////////////////////////////////////



#     import datetime
# import requests_cache
# import openmeteo_requests
# from retry_requests import retry

    # import datetime
    # import requests_cache
    # import openmeteo_requests
    # from retry_requests import retry

    # # Set up caching and retry session
    # cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    # retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    # openmeteo = openmeteo_requests.Client(session=retry_session)

    # # Define location
    # latitude = -4.26
    # longitude = 15.28
    # url = "https://api.open-meteo.com/v1/forecast"

    # # Get current UTC time and one hour prior
    # current_time = datetime.datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    # one_hour_prior = current_time - datetime.timedelta(hours=1)

    # # Format timestamps
    # current_time_str = current_time.strftime("%Y-%m-%dT%H:00")
    # one_hour_prior_str = one_hour_prior.strftime("%Y-%m-%dT%H:00")

    # # API request parameters
    # params = {
    #     "latitude": latitude,
    #     "longitude": longitude,
    #     "current": ["temperature_2m", "is_day", "rain"],
    #     "hourly": ["temperature_2m", "rain"],
    #     "timezone": "UTC"
    # }

    # # Fetch weather data
    # responses = openmeteo.weather_api(url, params=params)
    # response = responses[0]

    # # Extract current weather data
    # current = response.Current()
    # current_temperature = current.Variables(0).Value()
    # current_is_day = current.Variables(1).Value()
    # current_rain = current.Variables(2).Value()

    # # Extract hourly data
    # hourly = response.Hourly()
    # time_series = hourly.Time()  # List of timestamps
    # temperature_series = hourly.Variables(0).Values(0)  # Corrected to access temperature values
    # rain_series = hourly.Variables(1).Values(0)  # Corrected to access rain values

    # # Ensure time_series is a list of timestamps and perform index search
    # if isinstance(time_series, list):
    #     try:
    #         prior_index = time_series.index(one_hour_prior_str)
    #         prior_temperature = temperature_series[prior_index]
    #         prior_rain = rain_series[prior_index]
    #     except ValueError:
    #         prior_temperature = None
    #         prior_rain = None
    # else:
    #     prior_temperature = None
    #     prior_rain = None


    # delta = current_temperature - prior_temperature

    # print(prior_temperature)

    # Print results
    # print(f"Coordinates: {response.Latitude()}°N {response.Longitude()}°E")
    # print(f"Elevation: {response.Elevation()} m")
    # print(f"Timezone: {response.Timezone()} ({response.TimezoneAbbreviation()})")
    # print(f"UTC Offset: {response.UtcOffsetSeconds()} s\n")

    # print("🌡️ **Current Weather:**")
    # print(f"Temperature: {current_temperature}°C")
    # print(f"Is Daytime: {'Yes' if current_is_day else 'No'}")
    # print(f"Rain: {current_rain} mm\n")

    # print("🌡️ **Weather 1 Hour Ago:**")
    # if prior_temperature is not None:
    #     print(f"Temperature: {prior_temperature}°C")
    #     print(f"Rain: {prior_rain} mm")
    # else:
    #     print("No data available for the previous hour.")

    #     import requests
    # import pandas as pd

    # Define city coordinates
    