import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import openmeteo_requests
import requests_cache
from retry_requests import retry
from datetime import datetime, timedelta, timezone
from datetime import datetime
import pytz
import time

# st.set_page_config(page_title="Deuterium", layout="wide")

def show_home():

    # ----------------------------------- SECTION 1 -----------------------------------
    # Title
    with st.container():
        st.title("Deuterium")

    # ----------------------------------- API SETUP -----------------------------------
    # Open-Meteo API client Setup
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": -4.26,
        "longitude": 15.28,
        "current": ["temperature_2m", "is_day", "rain"],
        "hourly": "temperature_2m",
        "timezone": "auto"
    }
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]
   
    # Current values
    current = response.Current()
    current_temperature = current.Variables(0).Value()

    # ----------------------------------- SECTION 2 -----------------------------------
    # Body
    with st.container(border=True):

        col1, col2 = st.columns([3, 1], vertical_alignment="center")
        # premier marche
        animation_url = '''https://my.spline.design/rain-47b37a346f3d812f302028e764ef8ffe/'''
        
        # animation_url = '''https://app.spline.design/file/710e93c1-1976-48d0-a841-9873ae424d37'''
        # animation_url = '''https://app.spline.design'''

        with col1:
            # components.iframe("https://my.spline.design/rain-47b37a346f3d812f302028e764ef8ffe/", 
            # height=400)

            # https://app.spline.design/file/710e93c1-1976-48d0-a841-9873ae424d37

            # components.iframe("https://app.spline.design/file/710e93c1-1976-48d0-a841-9873ae424d37", 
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
            st.subheader("Brazzaville")

            brazzaville_time = datetime.now(timezone(timedelta(hours=1)))

            # Split into date and time
            date_part = brazzaville_time.date()
            time_part = brazzaville_time.time()

            # Display
            date_str = brazzaville_time.strftime("%Y-%m-%d")
            time_str = brazzaville_time.strftime("%H:%M")

            st.text(date_str + "  /  " + time_str)
           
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
            
    # ----------------------------------- SECTION 3 -----------------------------------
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
            Just choose a city and click "Get Rain Prediction" to see the forecast. 
            Head over to the predict page for a forcast.'''

            st.markdown(text3)