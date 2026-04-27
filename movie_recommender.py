# ============================================================
#  Movie Recommendation System
#  Two approaches: Content-Based + Collaborative Filtering
#  Skills: pandas, scikit-learn (cosine similarity), Flask UI
#  Run: python movie_recommender.py  → open http://127.0.0.1:5000
# ============================================================

# ── 1. IMPORTS ───────────────────────────────────────────────
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask import Flask, request, jsonify, render_template_string
import json

# ── 2. LOAD DATA ─────────────────────────────────────────────
movies  = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

print(f"Movies  : {len(movies)} rows")
print(f"Ratings : {len(ratings)} rows")
print(movies.head())

# ── 3. CONTENT-BASED FILTERING ───────────────────────────────
# Idea: "If you liked Movie A, find movies with similar genres/director"
# Method: TF-IDF on genres+director → cosine similarity matrix

# Combine genre + director into one text feature
movies["features"] = movies["genres"].str.replace("|", " ") + " " + movies["director"]

# TF-IDF turns text into a matrix of numbers
# Each movie becomes a vector — similar movies have similar vectors
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["features"])

# Cosine similarity measures angle between vectors (1 = identical, 0 = unrelated)
content_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Map movie title → index for fast lookups
title_to_idx = pd.Series(movies.index, index=movies["title"]).to_dict()
idx_to_title = movies["title"].to_dict()

def content_based_recommend(movie_title, n=5):
    """Return top-N movies similar to movie_title by content."""
    if movie_title not in title_to_idx:
        return []
    idx = title_to_idx[movie_title]
    sim_scores = list(enumerate(content_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:n]  # exclude self
    results = []
    for i, score in sim_scores:
        row = movies.iloc[i]
        results.append({
            "title":      row["title"],
            "genres":     row["genres"],
            "year":       int(row["year"]),
            "director":   row["director"],
            "avg_rating": float(row["avg_rating"]),
            "similarity": round(float(score), 3),
        })
    return results

# ── 4. COLLABORATIVE FILTERING ───────────────────────────────
# Idea: "Users who liked what you liked also liked these movies"
# Method: User-item matrix → cosine similarity between users

# Build user × movie rating matrix (NaN = not rated)
user_movie_matrix = ratings.pivot_table(
    index="user_id", columns="movie_id", values="rating"
)

# Fill NaN with 0 for similarity calculation
matrix_filled = user_movie_matrix.fillna(0)

# Cosine similarity between users
user_sim = cosine_similarity(matrix_filled)
user_sim_df = pd.DataFrame(user_sim,
                            index=user_movie_matrix.index,
                            columns=user_movie_matrix.index)

def collaborative_recommend(user_id, n=5):
    """Return top-N movie recommendations for a user_id."""
    if user_id not in user_sim_df.index:
        return []

    # Find top 10 similar users (excluding self)
    similar_users = user_sim_df[user_id].drop(user_id).nlargest(10).index

    # Movies the target user has already rated
    already_rated = set(ratings[ratings["user_id"] == user_id]["movie_id"])

    # Weighted average of similar users' ratings
    scores = {}
    for sim_user in similar_users:
        sim_score = user_sim_df.loc[user_id, sim_user]
        sim_ratings = ratings[ratings["user_id"] == sim_user]
        for _, row in sim_ratings.iterrows():
            mid = row["movie_id"]
            if mid not in already_rated:
                scores[mid] = scores.get(mid, 0) + row["rating"] * sim_score

    # Sort by score
    top_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    results = []
    for mid, score in top_movies:
        row = movies[movies["movie_id"] == mid]
        if not row.empty:
            r = row.iloc[0]
            results.append({
                "title":      r["title"],
                "genres":     r["genres"],
                "year":       int(r["year"]),
                "director":   r["director"],
                "avg_rating": float(r["avg_rating"]),
                "score":      round(float(score), 2),
            })
    return results

# ── 5. QUICK CLI TEST ─────────────────────────────────────────
print("\n── Content-Based: Movies similar to 'Inception' ──")
for r in content_based_recommend("Inception", n=5):
    print(f"  {r['title']} ({r['year']}) — similarity: {r['similarity']}")

print("\n── Collaborative: Recommendations for User #1 ──")
for r in collaborative_recommend(1, n=5):
    print(f"  {r['title']} ({r['year']}) — score: {r['score']}")

# ── 6. FLASK WEB UI ──────────────────────────────────────────
app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🎬 Movie Recommender</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #0f0f1a; color: #e0e0e0; min-height: 100vh; }
  header { background: linear-gradient(135deg, #1a1a2e, #16213e); padding: 2rem; text-align: center; border-bottom: 2px solid #e94560; }
  header h1 { font-size: 2.2rem; color: #e94560; letter-spacing: 2px; }
  header p  { color: #aaa; margin-top: 0.4rem; }
  .container { max-width: 900px; margin: 2rem auto; padding: 0 1.5rem; }
  .tabs { display: flex; gap: 0; margin-bottom: 2rem; border-radius: 10px; overflow: hidden; border: 1px solid #333; }
  .tab { flex: 1; padding: 0.9rem; text-align: center; cursor: pointer; background: #1a1a2e; color: #aaa; font-weight: 600; transition: all 0.2s; }
  .tab.active { background: #e94560; color: white; }
  .panel { display: none; } .panel.active { display: block; }
  .card { background: #1a1a2e; border: 1px solid #2a2a4a; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem; }
  .card h2 { color: #e94560; margin-bottom: 1rem; font-size: 1.1rem; }
  select, input[type=number] {
    width: 100%; padding: 0.75rem 1rem; border-radius: 8px;
    border: 1px solid #333; background: #0f0f1a; color: #e0e0e0;
    font-size: 1rem; margin-bottom: 1rem; appearance: none;
  }
  button {
    width: 100%; padding: 0.85rem; border: none; border-radius: 8px;
    background: linear-gradient(135deg, #e94560, #c0392b);
    color: white; font-size: 1rem; font-weight: 700; cursor: pointer;
    letter-spacing: 1px; transition: opacity 0.2s;
  }
  button:hover { opacity: 0.85; }
  .results { margin-top: 1.5rem; }
  .movie-card {
    background: #16213e; border: 1px solid #2a2a4a; border-radius: 10px;
    padding: 1rem 1.2rem; margin-bottom: 0.8rem;
    display: flex; justify-content: space-between; align-items: center;
    transition: border-color 0.2s;
  }
  .movie-card:hover { border-color: #e94560; }
  .movie-info h3 { color: #ffffff; font-size: 1rem; margin-bottom: 0.2rem; }
  .movie-info p  { color: #888; font-size: 0.82rem; }
  .badge {
    background: #e94560; color: white; padding: 0.3rem 0.7rem;
    border-radius: 20px; font-size: 0.8rem; font-weight: 700; white-space: nowrap;
  }
  .badge.green { background: #27ae60; }
  .loading { text-align: center; color: #e94560; padding: 2rem; font-size: 1.1rem; display: none; }
  .star { color: #f1c40f; }
  .empty { text-align: center; color: #555; padding: 2rem; }
</style>
</head>
<body>
<header>
  <h1>🎬 Movie Recommender</h1>
  <p>Content-Based &amp; Collaborative Filtering · Built with Python + scikit-learn</p>
</header>
<div class="container">
  <div class="tabs">
    <div class="tab active" onclick="switchTab('content')">🎭 By Movie Title</div>
    <div class="tab" onclick="switchTab('collab')">👥 By User Profile</div>
  </div>

  <!-- CONTENT-BASED -->
  <div id="content" class="panel active">
    <div class="card">
      <h2>Find movies similar to one you love</h2>
      <select id="movieSelect">
        <option value="">— Select a movie —</option>
        {% for title in movie_titles %}
        <option value="{{ title }}">{{ title }}</option>
        {% endfor %}
      </select>
      <button onclick="getContentRecs()">🔍 Get Recommendations</button>
    </div>
    <div class="loading" id="loadContent">Finding similar movies...</div>
    <div class="results" id="contentResults"></div>
  </div>

  <!-- COLLABORATIVE -->
  <div id="collab" class="panel">
    <div class="card">
      <h2>Find movies based on users with similar taste</h2>
      <input type="number" id="userId" placeholder="Enter User ID (1–80)" min="1" max="80">
      <button onclick="getCollabRecs()">🔍 Get Recommendations</button>
    </div>
    <div class="loading" id="loadCollab">Analysing user similarities...</div>
    <div class="results" id="collabResults"></div>
  </div>
</div>

<script>
function switchTab(tab) {
  document.querySelectorAll('.tab').forEach((t,i) => t.classList.toggle('active', ['content','collab'][i]===tab));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.getElementById(tab).classList.add('active');
}

function movieCard(m, badge, badgeClass='') {
  const genres = m.genres.split('|').join(' · ');
  const badgeHtml = `<span class="badge ${badgeClass}">${badge}</span>`;
  return `<div class="movie-card">
    <div class="movie-info">
      <h3>${m.title} <span style="color:#888;font-weight:400">(${m.year})</span></h3>
      <p>${genres} · ${m.director} · <span class="star">★</span> ${m.avg_rating}</p>
    </div>
    ${badgeHtml}
  </div>`;
}

async function getContentRecs() {
  const title = document.getElementById('movieSelect').value;
  if (!title) { alert('Please select a movie first!'); return; }
  document.getElementById('loadContent').style.display='block';
  document.getElementById('contentResults').innerHTML='';
  const res = await fetch(`/recommend/content?title=${encodeURIComponent(title)}`);
  const data = await res.json();
  document.getElementById('loadContent').style.display='none';
  if (!data.length) { document.getElementById('contentResults').innerHTML='<div class="empty">No results found.</div>'; return; }
  document.getElementById('contentResults').innerHTML = data.map(m => movieCard(m, `${(m.similarity*100).toFixed(0)}% match`)).join('');
}

async function getCollabRecs() {
  const uid = document.getElementById('userId').value;
  if (!uid) { alert('Please enter a user ID!'); return; }
  document.getElementById('loadCollab').style.display='block';
  document.getElementById('collabResults').innerHTML='';
  const res = await fetch(`/recommend/collab?user_id=${uid}`);
  const data = await res.json();
  document.getElementById('loadCollab').style.display='none';
  if (!data.length) { document.getElementById('collabResults').innerHTML='<div class="empty">No results found for this user.</div>'; return; }
  document.getElementById('collabResults').innerHTML = data.map(m => movieCard(m, `Score: ${m.score}`, 'green')).join('');
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    titles = sorted(movies["title"].tolist())
    return render_template_string(HTML, movie_titles=titles)

@app.route("/recommend/content")
def api_content():
    title = request.args.get("title", "")
    recs  = content_based_recommend(title, n=8)
    return jsonify(recs)

@app.route("/recommend/collab")
def api_collab():
    user_id = int(request.args.get("user_id", 1))
    recs    = collaborative_recommend(user_id, n=8)
    return jsonify(recs)

# ── 7. RUN ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n✅ Starting Movie Recommender...")
    print("   Open your browser → http://127.0.0.1:5000\n")
    app.run(debug=True)
