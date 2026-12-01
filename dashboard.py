import joblib
import streamlit as st

from engine import DEFAULT_WEIGHTS
from train import MODEL

st.set_page_config(page_title="Movie Recommendations", layout="wide")
st.title("Movie Recommendations")
st.caption("MovieLens 20M · personalized and genre-based discovery")


@st.cache_resource
def load_engine():
    return joblib.load(MODEL)


if not MODEL.exists():
    st.info("Run the training pipeline to create the recommendation engine.")
    st.stop()
engine = load_engine()
user = st.number_input("MovieLens user ID (0 for a new user)", min_value=0, step=1)
genres = sorted(set("|".join(engine.movies.genres).split("|")) - {"(no genres listed)"})
preferences = st.multiselect("Favorite genres", genres)
columns = st.columns(3)
weights = tuple(col.slider(label, 0.0, 1.0, default, 0.05)
                for col, label, default in zip(columns, ("User CF", "Item CF", "Content"), DEFAULT_WEIGHTS))
if sum(weights) == 0:
    st.warning("Choose at least one positive weight.")
    st.stop()
if user not in engine.users:
    st.caption("Using genre preferences and movie popularity for this user.")
positions = engine.recommend(user, preferences, weights=weights)
st.dataframe(engine.movies.iloc[positions][["title", "genres"]], hide_index=True, use_container_width=True)
