import streamlit as st
import pandas as pd
import pydeck as pdk
from streamlit_folium import folium_static
import folium



def show_explore():

    tab1, tab2, tab3 = st.tabs(["Brazzaville", "Pointe-Noire", "Dolisie"])

    with tab1:

        # Create the map
        m1 = folium.Map(location=[-4.26, 15.28], zoom_start=12)

        #Marker with weather info
        folium.Marker(
            [-4.26, 15.28],
            popup="Brazzaville: 10 C, Sunny",
            icon=folium.Icon(color="green")
        ).add_to(m1)
        folium.Marker(
            [-4.7692, 11.8664],
            popup="Pointe-Noire: 10 C, Sunny",
            icon=folium.Icon(color="blue")
        ).add_to(m1)
        folium.Marker(
            [-4.1991, 12.6675],
            popup="Dolisie: 10 C, Sunny",
            icon=folium.Icon(color="red")
        ).add_to(m1)

        #Render the map
        folium_static(m1)


    with tab2:
  
        # Create the map
        m1 = folium.Map(location=[-4.7692, 11.8664], zoom_start=12)

        #Marker with weather info
        folium.Marker(
            [-4.26, 15.28],
            popup="Brazzaville: 10 C, Sunny",
            icon=folium.Icon(color="green")
        ).add_to(m1)
        folium.Marker(
            [-4.7692, 11.8664],
            popup="Pointe-Noire: 10 C, Sunny",
            icon=folium.Icon(color="blue")
        ).add_to(m1)
        folium.Marker(
            [-4.1991, 12.6675],
            popup="Dolisie: 10 C, Sunny",
            icon=folium.Icon(color="red")
        ).add_to(m1)

        #Render the map
        folium_static(m1)

    with tab3:
        
        # Create the map
        m1 = folium.Map(location=[-4.1991, 12.6675], zoom_start=12)

        #Marker with weather info
        folium.Marker(
            [-4.26, 15.28],
            popup="Brazzaville: 10 C, Sunny",
            icon=folium.Icon(color="green")
        ).add_to(m1)
        folium.Marker(
            [-4.7692, 11.8664],
            popup="Pointe-Noire: 10 C, Sunny",
            icon=folium.Icon(color="blue")
        ).add_to(m1)
        folium.Marker(
            [-4.1991, 12.6675],
            popup="Dolisie: 10 C, Sunny",
            icon=folium.Icon(color="red")
        ).add_to(m1)

        #Render the map
        folium_static(m1)
        
    


#     st.write("ok la")
#     st.title("bien")

#     # Brazzaville coordinates
#     latitude = -4.2634
#     longitude = 15.2429

#     # Create a DataFrame with location
#     df = pd.DataFrame({"lat": [latitude], "lon": [longitude]})

#     # Display the map
#     st.map(df)
#     st.map()

# #     import streamlit as st
# # import pandas as pd

# # Sample weather data
#     weather_data = {
#         "Latitude": [-4.2634],
#         "Longitude": [15.2429],
#         "Wind Speed (km/h)": [15.8],
#         "Wind Direction (°)": [135]  # Example direction (135° = Southeast)
#     }

#     df = pd.DataFrame(weather_data)

#     # Define the Pydeck layer for wind direction
#     wind_layer = pdk.Layer(
#         "ScatterplotLayer",
#         df,
#         get_position=["Longitude", "Latitude"],
#         get_radius=50000,  # Adjust size
#         get_fill_color=[255, 0, 0, 160],  # Red color for wind points
#         pickable=True,
#     )

#     # Define Pydeck view
#     view_state = pdk.ViewState(latitude=-4.2634, longitude=15.2429, zoom=6, pitch=50)

#     # Render map
#     st.pydeck_chart(pdk.Deck(layers=[wind_layer], initial_view_state=view_state))

#     # Display weather data
#     st.write("### 🌬 Wind Data for Brazzaville:")
#     st.write(df)


# #     import streamlit as st
# # import pandas as pd
# # import pydeck as pdk

#     # Sample data (Replace with API response)
#     weather_data = {
#         "Latitude": [-4.2634],
#         "Longitude": [15.2429],
#         "Rain (mm)": [2.5],
#         "Pressure (hPa)": [1012]
#     }

#     df = pd.DataFrame(weather_data)

#     # Define the Pydeck layer for rain intensity
#     rain_layer = pdk.Layer(
#         "HeatmapLayer",
#         df,
#         get_position=["Longitude", "Latitude"],
#         get_weight="Rain (mm)",  # More rain = brighter heatmap
#         radius_pixels=100,
#     )

#     # Define Pydeck view
#     view_state = pdk.ViewState(latitude=-4.2634, longitude=15.2429, zoom=6, pitch=50)

#     # Render map
#     st.pydeck_chart(pdk.Deck(layers=[rain_layer], initial_view_state=view_state))

#     # Display weather data
#     st.write("### 🌧 Rain & Pressure Data for Brazzaville:")
#     st.write(df)




import streamlit as st
import pandas as pd
import numpy as np

chart_data = pd.DataFrame(np.random.randn(20, 3), columns=["a", "b", "c"])

st.line_chart(chart_data)