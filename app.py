import streamlit as st
# st.set_page_config(page_title="Deuterium", layout="wide")
from streamlit_option_menu import option_menu
from predict import show_predict
from explore import show_explore
from terms import show_terms
from home import show_home

with st.sidebar:
    page = option_menu(
        menu_title=None,
        options=["Home", "Predict", "Explore", "Terms"],
        icons=["house", "cloud-upload", "search", "file-text"]
    )

if page == "Home":
    show_home()

elif page == "Predict":
    show_predict()

elif page == "Explore":
    show_explore()

else:
    show_terms()