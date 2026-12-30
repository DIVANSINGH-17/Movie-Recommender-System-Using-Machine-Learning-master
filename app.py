"""Streamlit entry point: ``streamlit run app.py``.

Based on the original application by Bappy Ahmed (2021), updated by Malhar Nikam.
"""

import streamlit as st

from movie_recommender.exceptions import MovieRecommenderError
from movie_recommender.ui import account, state
from movie_recommender.ui.pages import (
    browse,
    home,
    insights,
    library,
    similar,
    taste,
    together,
)

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

try:
    state.get_application()
except MovieRecommenderError as error:
    st.error(f"The recommender could not start: {error}")
    st.stop()

page = st.navigation(
    [
        st.Page(home.render, title="Home", url_path="home", default=True),
        st.Page(similar.render, title="Find similar", url_path="similar"),
        st.Page(browse.render, title="Browse", url_path="browse"),
        st.Page(together.render, title="Watch together", url_path="together"),
        st.Page(library.render, title="My library", url_path="library"),
        st.Page(taste.render, title="My taste", url_path="taste"),
        st.Page(insights.render, title="Insights", url_path="insights"),
    ]
)
account.sidebar(state.current_user())
state.show_notice()
page.run()
