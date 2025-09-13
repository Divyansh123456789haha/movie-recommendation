from fastapi import FastAPI, Query
from difflib import get_close_matches
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.cluster import KMeans
from scipy.sparse import hstack
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

df = pd.read_csv("imdb_top_movies.csv") 


df["Genre"] = df["Genre"].fillna("").apply(lambda x: [g.strip() for g in x.split(",")])


tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
plot_features = tfidf.fit_transform(df["description"].fillna(""))

mlb = MultiLabelBinarizer()
genre_features = mlb.fit_transform(df["Genre"])


X = hstack([plot_features, genre_features])


best_k = 5  
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X)

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
import difflib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
#example
movie_titles = ["Inception", "The Dark Knight", "Interstellar", "Pulp Fiction", "Forrest Gump"]

def find_movie_index(title, movie_titles):
    for i, m in enumerate(movie_titles):
        if m.lower() == title.lower():
            return i
    return None

def suggest_movie(title, movie_titles):
    matches = difflib.get_close_matches(title, movie_titles, n=1, cutoff=0.6)
    return matches[0] if matches else None

@app.get("/recommend")
def recommend(movie: str = Query(..., description="Movie title")):
    idx = find_movie_index(movie, movie_titles)
    
    if idx is not None:
        # Dummy recommendations (same cluster logic can be added)
        recs = [m for m in movie_titles if m.lower() != movie.lower()]
        return {"status": "found", "recommendations": recs}
    
    suggestion = suggest_movie(movie, movie_titles)
    if suggestion:
        return {"status": "suggest", "suggestion": suggestion}
    
    return {"status": "not_found"}
