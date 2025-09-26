import streamlit as st
import pandas as pd
import pickle
from fuzzywuzzy import process
import numpy as np

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ CLEAN CSS STYLING ------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');
    
    /* Global Styles */
    .stApp {
        background-color: #fafafa;
        font-family: 'Inter', sans-serif;
    }
    
    .main-content {
        background: white;
        border-radius: 8px;
        padding: 2rem;
        margin: 1rem 0;
        border: 1px solid #e5e5e5;
    }

    /* Header Styles */
    .clean-header {
        text-align: center;
        padding: 2rem 0;
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        margin-bottom: 2rem;
    }
    
    .header-title {
        font-size: 2.5rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        font-size: 1.1rem;
        font-weight: 400;
        opacity: 0.9;
    }
    
    /* Movie Card Styles */
    .movie-card {
        background: white;
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
        border: 1px solid #e5e5e5;
        position: relative;
    }
    
    .movie-rank {
        position: absolute;
        top: 1rem;
        right: 1rem;
        background-color: #2563eb;
        color: white;
        width: 32px;
        height: 32px;
        border-radius: 4px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 500;
        font-size: 0.9rem;
    }
    
    .movie-title {
        font-size: 1.2rem;
        font-weight: 500;
        color: #1f2937;
        margin-bottom: 0.75rem;
        padding-right: 50px;
        line-height: 1.4;
    }
    
    .movie-genres {
        color: #6b7280;
        font-size: 0.95rem;
        font-weight: 400;
        padding: 0.5rem 1rem;
        background-color: #f3f4f6;
        border-radius: 20px;
        display: inline-block;
    }
    
    /* Input Styles */
    .stTextInput > div > div > input {
        border-radius: 6px;
        border: 1px solid #d1d5db;
        padding: 0.75rem;
        font-size: 1rem;
        background-color: white;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #2563eb;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.1);
    }
    
    /* Button Styles */
    .stButton > button {
        background-color: #2563eb;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        font-size: 1rem;
    }
    
    .stButton > button:hover {
        background-color: #1d4ed8;
    }
    
    /* Sidebar Styles */
    .css-1d391kg {
        background-color: white;
        border-right: 1px solid #e5e5e5;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1f2937;
        margin-bottom: 1.5rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e5e5e5;
    }
    
    /* Stats Cards */
    .stats-card {
        background-color: white;
        border: 1px solid #e5e5e5;
        padding: 1rem;
        border-radius: 6px;
        margin: 0.5rem 0;
        text-align: center;
    }
    
    .stats-number {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2563eb;
        display: block;
    }
    
    .stats-label {
        font-size: 0.875rem;
        color: #6b7280;
        font-weight: 400;
    }
    
    /* Slider Styles */
    .stSlider > div > div > div > div {
        background-color: #2563eb;
    }
    
    /* Success/Warning/Error Messages */
    .stSuccess, .stWarning, .stError {
        border-radius: 6px;
        border: none;
    }
    
    /* Remove default streamlit styling */
    .stMarkdown {
        color: #374151;
    }
    
    /* Input placeholder styling */
    .stTextInput > div > div > input::placeholder {
        color: #9ca3af;
    }
</style>
""", unsafe_allow_html=True)

# ------------------ LOAD PRETRAINED MODEL & DATA ------------------
@st.cache_resource
def load_model_and_data():
    try:
        with open("knn_model.pkl", "rb") as f:
            knn_model = pickle.load(f)
        with open("user_item_matrix.pkl", "rb") as f:
            user_item_matrix = pickle.load(f)
        movies = pd.read_pickle("movies.pkl")
        ratings = pd.read_pickle("movie_ratings.pkl")
        return knn_model, user_item_matrix, movies, ratings
    except FileNotFoundError:
        st.error("Missing required pickle files. Please run your training script first.")
        return None, None, None, None

knn_model, user_item_matrix, movies, ratings = load_model_and_data()

# ------------------ RECOMMENDER FUNCTION ------------------
def recommender(movie_name, matrix, knn_model, n_recs=5):
    """Finds similar movies using KNN and fuzzy string matching."""
    try:
        idx = process.extractOne(movie_name, movies['title'])[2]
    except Exception:
        return []

    distances, indices = knn_model.kneighbors(matrix[idx].reshape(1, -1), n_neighbors=n_recs+1)
    recommended_movies = []
    for i in indices[0]:
        if i != idx:  # Skip the same movie
            movie_title = movies.iloc[i]['title']
            movie_genres = movies.iloc[i]['genres'] if 'genres' in movies.columns else "Unknown"
            recommended_movies.append({
                "title": movie_title,
                "genres": movie_genres
            })
    return recommended_movies

# ------------------ STREAMLIT APP ------------------
def display_movie_card(movie: dict, rank: int):
    st.markdown(f"""
    <div class="movie-card">
        <div class="movie-rank">{rank}</div>
        <div class="movie-title">{movie['title']}</div>
        <div class="movie-genres">{movie['genres']}</div>
    </div>
    """, unsafe_allow_html=True)

def main():
    # Clean Header
    st.markdown("""
    <div class="clean-header">
        <div class="header-title">Movie Recommendation System</div>
        <div class="header-subtitle">Find movies similar to your favorites</div>
    </div>
    """, unsafe_allow_html=True)

    if knn_model is None:
        st.stop()

    # Sidebar
    with st.sidebar:
        st.markdown('<div class="section-header">Settings</div>', unsafe_allow_html=True)
        n_recommendations = st.slider(
            "Number of Recommendations", 
            min_value=1, 
            max_value=20, 
            value=5
        )

        st.markdown('<div class="section-header">Dataset Statistics</div>', unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="stats-card">
            <span class="stats-number">{len(movies):,}</span>
            <span class="stats-label">Total Movies</span>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="stats-card">
            <span class="stats-number">{len(ratings):,}</span>
            <span class="stats-label">Total Ratings</span>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="stats-card">
            <span class="stats-number">{ratings['userId'].nunique():,}</span>
            <span class="stats-label">Unique Users</span>
        </div>
        """, unsafe_allow_html=True)

    # Main content
    st.markdown('<div class="section-header">Find Similar Movies</div>', unsafe_allow_html=True)
    
    movie_input = st.text_input(
        "Enter a movie name:", 
        placeholder="Type a movie title here..."
    )
    
    if st.button("Get Recommendations"):
        if movie_input.strip():
            with st.spinner("Finding similar movies..."):
                results = recommender(movie_input, user_item_matrix.values, knn_model, n_recommendations)
            
            if results:
                st.markdown('<div class="section-header">Recommended Movies</div>', unsafe_allow_html=True)
                for i, movie in enumerate(results, start=1):
                    display_movie_card(movie, i)
            else:
                st.warning(f"No recommendations found for '{movie_input}'. Please try a different movie title.")
        else:
            st.warning("Please enter a movie name.")

if __name__ == "__main__":
    main()