import streamlit as st
import pandas as pd
import pydeck as pdk
from streamlit_folium import folium_static
import folium
import requests
import altair as alt

# Locations Setting 
locations = [
        {"name": "Brazzaville", "lat": -4.26, "lon": 15.28 , "color": "green"},
        {"name": "Pointe-Noire", "lat": -4.7692, "lon": 11.8664, "color": "blue"},
        {"name": "Dolisie", "lat": -4.1991, "lon": 12.6675, "color": "red"},
    ]

all_data = []

for loc in locations:
    city = loc["name"]
    lat = loc["lat"]
    lon = loc["lon"]
    
    # API request
    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,rain"
        f"&hourly=temperature_2m,rain"
        f"&timezone=auto"
    )
    resp = requests.get(url)
    data = resp.json()
    
    # Extract hourly data
    hourly = data.get("hourly", {})
    time_list = hourly.get("time", [])
    temp_list = hourly.get("temperature_2m", [])
    rain_list = hourly.get("rain", [])
    
    df = pd.DataFrame({
        "time": pd.to_datetime(time_list),
        "temperature": temp_list,
        "rain": rain_list
    })
    
    df["city"] = city
    df["rain_binary"] = df["rain"].apply(lambda x: 1 if x > 0 else 0)
    df["temp_change"] = df["temperature"].diff()
    df["hour"] = df["time"].dt.hour
    
    all_data.append(df)

df_all = pd.concat(all_data, ignore_index=True)


# Create a dictionary with latest temperature and rain for each city
latest_weather = {}
for city in df_all["city"].unique():
    df_city = df_all[df_all["city"] == city]
    latest = df_city.iloc[-1]  # last row
    temp = latest["temperature"]
    rain = latest["rain"]
    latest_weather[city] = f"{temp:.1f}°C, Rain {rain:.1f} mm"


def show_explore():
    st.title("Explore")

# ----------------------------- MAPS -----------------------------
    st.header("Maps", divider="red")

    tab1, tab2, tab3 = st.tabs(["Brazzaville", "Pointe-Noire", "Dolisie"])

    # Define tab centers
    tab_centers = {
        "tab1": [-4.26, 15.28],       # Brazzaville
        "tab2": [-4.7692, 11.8664],   # Pointe-Noire
        "tab3": [-4.1991, 12.6675],   # Dolisie
    }

    # Map to creation
    def create_map(center):
        m = folium.Map(location=center, zoom_start=12)
        for loc in locations:
            city = loc["name"]
            lat = loc["lat"]
            lon = loc["lon"]
            color = loc["color"]
            folium.Marker(
                [lat, lon],
                popup=latest_weather[city],
                icon=folium.Icon(color=color)

            ).add_to(m)
        return m
 
    # Example using Streamlit tabs
    with tab1:
        folium_static(create_map(tab_centers["tab1"]))

    with tab2:
        folium_static(create_map(tab_centers["tab2"]))

    with tab3:
        folium_static(create_map(tab_centers["tab3"]))
    st.divider()


# ----------------------------- CHARTS -----------------------------
    # st.title("Charts")
    st.header("Charts", divider="red")

    tab4, tab5, tab6 = st.tabs(["Dataframe", "Rain", "Temperature"])
    
    with tab4:
        st.dataframe(df_all)

    with tab5:
        chart = alt.Chart(df_all).mark_line().encode(
            x="time:T",
            y="rain:Q",
            color="city:N"
        )
        st.altair_chart(chart, use_container_width=True)

    with tab6:
        chart = alt.Chart(df_all).mark_line().encode(
            x="time:T",
            y="temperature:Q",
            color="city:N"
        )
        st.altair_chart(chart, use_container_width=True)