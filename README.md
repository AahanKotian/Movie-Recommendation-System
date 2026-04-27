# 🎬 Movie Recommendation System

A Python ML project that recommends movies using two approaches — **Content-Based Filtering** (by genre & director similarity) and **Collaborative Filtering** (by matching users with similar taste). Comes with a full interactive web UI built with Flask.

---

## 🖥️ Web UI Preview

> Run the app and open `http://127.0.0.1:5000` in your browser

**Tab 1 — By Movie Title:** Select a movie → get 8 similar recommendations with a % match score  
**Tab 2 — By User Profile:** Enter a User ID (1–80) → get personalized picks based on what similar users rated highly

---

## 🔍 Two Recommendation Approaches

### 1. Content-Based Filtering
- Combines each movie's **genres + director** into a text feature
- Uses **TF-IDF** to convert text into numeric vectors
- Computes **cosine similarity** between all movie vectors
- Returns the most similar movies to the one you select

### 2. Collaborative Filtering
- Builds a **user × movie rating matrix** from 2,500+ ratings
- Computes **cosine similarity between users**
- Finds your top-10 most similar users
- Recommends movies they loved that you haven't seen yet

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` | Data loading and pivot table construction |
| `scikit-learn` TF-IDF | Convert text features to numeric vectors |
| `scikit-learn` cosine_similarity | Measure similarity between movies/users |
| `Flask` | Lightweight web server + REST API |
| HTML/CSS/JS | Interactive browser UI (dark theme) |

---

## 🚀 How to Run

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/movie-recommender.git
cd movie-recommender
```

**2. Install dependencies**
```bash
pip install pandas scikit-learn flask
```

**3. Run the app**
```bash
python movie_recommender.py
```

**4. Open your browser**
```
http://127.0.0.1:5000
```

---

## 📁 Project Structure

```
movie-recommender/
│
├── movie_recommender.py   # Full recommender + Flask web app
├── movies.csv             # 98 movies with genres, director, ratings
├── ratings.csv            # 2,500+ ratings from 80 simulated users
└── README.md
```

---

## 📊 Dataset

**movies.csv** — 98 well-known films

| Column | Description |
|---|---|
| `movie_id` | Unique ID |
| `title` | Movie title |
| `genres` | Pipe-separated genres (e.g. `Action\|Thriller\|Crime`) |
| `year` | Release year |
| `director` | Director name |
| `avg_rating` | Average critic rating (out of 10) |

**ratings.csv** — Simulated user ratings

| Column | Description |
|---|---|
| `user_id` | User ID (1–80) |
| `movie_id` | Movie ID |
| `rating` | Rating 0.5–5.0 |

---

## 💡 Example Results

**Content-Based → "Inception":**
1. Interstellar (94% match)
2. Tenet (91% match)
3. The Prestige (88% match)
4. The Dark Knight (85% match)
5. Memento (82% match)

**Collaborative → User #1:**
Recommendations based on what users with similar taste rated highly

---

## 🧠 What I Learned

- What **TF-IDF** is and how it converts text into numbers
- How **cosine similarity** works (angle between vectors)
- Difference between **content-based** vs **collaborative** filtering
- How to build a **user-item matrix** with `pivot_table`
- How to serve a Python app as a web page with **Flask**
- How to build a REST API with `@app.route`

---

*This is Project 3 of 5 in my Python Data/ML learning roadmap.*
