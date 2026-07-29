# AI Music Recommendation System

A collaborative filtering-based music recommendation engine that provides personalized song recommendations based on user listening habits and ratings.

## Overview

This system implements **user-based collaborative filtering** — a recommendation algorithm that suggests songs to a user by finding other users with similar taste profiles and recommending songs those similar users enjoyed. The algorithm uses **adjusted cosine similarity** (mean-centered) to account for differences in individual rating scales.

### How It Works

1. **User-Item Matrix** — All user ratings are organized into a matrix mapping users to songs.
2. **Similarity Computation** — Cosine similarity (mean-centered) is computed between users based on their overlapping ratings.
3. **Neighbor Selection** — The most similar users (neighbors) are identified for the target user.
4. **Rating Prediction** — Predicted ratings for unrated songs are computed as weighted averages of neighbors' ratings.
5. **Recommendation** — Songs with the highest predicted ratings are returned as recommendations.

## Project Structure

```
├── src/
│   ├── models/
│   │   └── models.py          # Data models (User, Song, Rating)
│   ├── engine/
│   │   ├── collaborative_filter.py  # Core collaborative filtering algorithm
│   │   └── recommendation_engine.py # High-level recommendation API
│   └── data/
│       └── sample_data.py     # Sample dataset for demos and testing
├── tests/
│   ├── test_models.py              # Unit tests for data models
│   ├── test_collaborative_filter.py # Tests for the filtering algorithm
│   └── test_recommendation_engine.py # Integration tests for the engine
├── demo.py                    # Interactive demo script
└── README.md
```

## Quick Start

### Run the Demo

```bash
python demo.py
```

This loads a sample dataset of 20 songs and 7 users with diverse music tastes, trains the model, and generates personalized recommendations for each user.

### Basic Usage

```python
from src.engine.recommendation_engine import RecommendationEngine
from src.models.models import Song, User

# Initialize engine
engine = RecommendationEngine()

# Add songs
engine.add_song(Song("s1", "Bohemian Rhapsody", "Queen", "Rock"))
engine.add_song(Song("s2", "Take Five", "Dave Brubeck", "Jazz"))

# Add users
engine.add_user(User("u1", "Alice"))
engine.add_user(User("u2", "Bob"))

# Add ratings (1.0 to 5.0)
engine.add_rating("u1", "s1", 5.0)
engine.add_rating("u2", "s1", 4.5)
engine.add_rating("u2", "s2", 4.0)

# Train and recommend
engine.train()
recommendations = engine.get_recommendations("u1", n=5)
for song, predicted_rating in recommendations:
    print(f"{song.title} by {song.artist} — {predicted_rating:.2f}⭐")
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Algorithm Details

- **Similarity Metric**: Adjusted cosine similarity (mean-centered ratings) to normalize for individual rating biases
- **Prediction Formula**: `pred(u, i) = mean(u) + Σ[sim(u,v) × (r(v,i) - mean(v))] / Σ|sim(u,v)|`
- **Configurable Parameters**:
  - `min_common_items` — Minimum overlapping ratings required to compare two users (default: 1)
  - `max_neighbors` — Maximum number of similar users considered for predictions (default: 20)

## Related Resources

- [SCRUM-102: Implement basic collaborative filtering recommendation algorithm](https://jira-ai-production.atlassian.net/browse/SCRUM-102)
- [AI Music Recommendation System Specifications](https://jira-ai-production.atlassian.net/wiki/spaces/JAPT/pages/66328/AI+Music+Recommendation+System)
