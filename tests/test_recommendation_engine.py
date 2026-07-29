"""Tests for the RecommendationEngine."""

import pytest

from src.engine.recommendation_engine import RecommendationEngine
from src.models.models import Rating, Song, User


@pytest.fixture
def engine():
    """Create a RecommendationEngine with sample data."""
    eng = RecommendationEngine(min_common_items=1, max_neighbors=10)

    songs = [
        Song("s1", "Song A", "Artist 1", "Rock"),
        Song("s2", "Song B", "Artist 2", "Rock"),
        Song("s3", "Song C", "Artist 3", "Pop"),
        Song("s4", "Song D", "Artist 4", "Pop"),
        Song("s5", "Song E", "Artist 5", "Jazz"),
    ]
    eng.add_songs(songs)

    users = [
        User("u1", "Alice"),
        User("u2", "Bob"),
        User("u3", "Charlie"),
    ]
    eng.add_users(users)

    # Alice and Bob have correlated tastes with clear variance
    eng.add_rating("u1", "s1", 5.0)
    eng.add_rating("u1", "s2", 2.0)
    eng.add_rating("u1", "s3", 4.0)

    eng.add_rating("u2", "s1", 4.5)
    eng.add_rating("u2", "s2", 1.5)
    eng.add_rating("u2", "s3", 3.5)
    eng.add_rating("u2", "s4", 4.0)  # Alice hasn't rated this

    # Charlie has different tastes
    eng.add_rating("u3", "s3", 2.0)
    eng.add_rating("u3", "s4", 1.5)
    eng.add_rating("u3", "s5", 5.0)

    eng.train()
    return eng


class TestEngineManagement:
    """Tests for song, user, and rating management."""

    def test_add_and_get_song(self):
        eng = RecommendationEngine()
        song = Song("s1", "Test Song", "Artist")
        eng.add_song(song)
        assert eng.get_song("s1") == song
        assert eng.song_count == 1

    def test_get_nonexistent_song(self):
        eng = RecommendationEngine()
        assert eng.get_song("unknown") is None

    def test_add_and_get_user(self):
        eng = RecommendationEngine()
        user = User("u1", "Alice")
        eng.add_user(user)
        assert eng.get_user("u1") == user
        assert eng.user_count == 1

    def test_get_nonexistent_user(self):
        eng = RecommendationEngine()
        assert eng.get_user("unknown") is None

    def test_add_rating_unknown_user_raises(self):
        eng = RecommendationEngine()
        eng.add_song(Song("s1", "Test", "Artist"))
        with pytest.raises(ValueError, match="User.*not found"):
            eng.add_rating("unknown", "s1", 4.0)

    def test_add_rating_unknown_song_raises(self):
        eng = RecommendationEngine()
        eng.add_user(User("u1", "Alice"))
        with pytest.raises(ValueError, match="Song.*not found"):
            eng.add_rating("u1", "unknown", 4.0)

    def test_add_multiple_songs(self):
        eng = RecommendationEngine()
        songs = [Song("s1", "A", "X"), Song("s2", "B", "Y")]
        eng.add_songs(songs)
        assert eng.song_count == 2

    def test_add_multiple_users(self):
        eng = RecommendationEngine()
        users = [User("u1", "Alice"), User("u2", "Bob")]
        eng.add_users(users)
        assert eng.user_count == 2

    def test_get_all_songs(self):
        eng = RecommendationEngine()
        songs = [Song("s1", "A", "X"), Song("s2", "B", "Y")]
        eng.add_songs(songs)
        all_songs = eng.get_all_songs()
        assert len(all_songs) == 2

    def test_get_all_users(self):
        eng = RecommendationEngine()
        users = [User("u1", "Alice"), User("u2", "Bob")]
        eng.add_users(users)
        all_users = eng.get_all_users()
        assert len(all_users) == 2

    def test_rating_count(self):
        eng = RecommendationEngine()
        eng.add_song(Song("s1", "A", "X"))
        eng.add_user(User("u1", "Alice"))
        eng.add_rating("u1", "s1", 4.0)
        assert eng.rating_count == 1

    def test_update_rating(self):
        eng = RecommendationEngine()
        eng.add_song(Song("s1", "A", "X"))
        eng.add_user(User("u1", "Alice"))
        eng.add_rating("u1", "s1", 3.0)
        eng.add_rating("u1", "s1", 5.0)  # Update
        assert eng.rating_count == 1
        ratings = eng.get_all_ratings()
        assert ratings[0].score == 5.0


class TestEngineRecommendations:
    """Tests for recommendation generation."""

    def test_recommendations_before_training_raises(self):
        eng = RecommendationEngine()
        eng.add_user(User("u1", "Alice"))
        with pytest.raises(RuntimeError, match="not been trained"):
            eng.get_recommendations("u1")

    def test_recommendations_unknown_user_raises(self, engine):
        with pytest.raises(ValueError, match="not found"):
            engine.get_recommendations("unknown")

    def test_recommendations_return_songs(self, engine):
        recs = engine.get_recommendations("u1", n=5)
        assert isinstance(recs, list)
        for song, rating in recs:
            assert isinstance(song, Song)
            assert isinstance(rating, float)

    def test_recommendations_exclude_rated(self, engine):
        recs = engine.get_recommendations("u1", n=10)
        rec_song_ids = {song.song_id for song, _ in recs}
        # Alice rated s1, s2, s3 — none should be in recommendations
        assert "s1" not in rec_song_ids
        assert "s2" not in rec_song_ids
        assert "s3" not in rec_song_ids

    def test_recommendations_sorted_descending(self, engine):
        recs = engine.get_recommendations("u1", n=10)
        if len(recs) >= 2:
            ratings_list = [rating for _, rating in recs]
            assert ratings_list == sorted(ratings_list, reverse=True)

    def test_similar_users(self, engine):
        similar = engine.get_similar_users("u1", n=5)
        assert isinstance(similar, list)
        for user, sim in similar:
            assert isinstance(user, User)
            assert isinstance(sim, float)
            assert sim > 0

    def test_similar_users_before_training_raises(self):
        eng = RecommendationEngine()
        eng.add_user(User("u1", "Alice"))
        with pytest.raises(RuntimeError, match="not been trained"):
            eng.get_similar_users("u1")

    def test_similar_users_unknown_user_raises(self, engine):
        with pytest.raises(ValueError, match="not found"):
            engine.get_similar_users("unknown")

    def test_predict_rating(self, engine):
        pred = engine.predict_rating("u1", "s4")
        assert pred is not None
        assert 1.0 <= pred <= 5.0

    def test_predict_rating_before_training_raises(self):
        eng = RecommendationEngine()
        with pytest.raises(RuntimeError, match="not been trained"):
            eng.predict_rating("u1", "s1")

    def test_training_invalidation(self, engine):
        """Adding new ratings should invalidate the trained model."""
        engine.add_song(Song("s99", "New Song", "New Artist"))
        engine.add_rating("u1", "s99", 4.0)
        assert not engine.is_trained

    def test_is_trained_property(self):
        eng = RecommendationEngine()
        assert not eng.is_trained
        eng.add_song(Song("s1", "A", "X"))
        eng.add_user(User("u1", "Alice"))
        eng.add_rating("u1", "s1", 4.0)
        eng.train()
        assert eng.is_trained
