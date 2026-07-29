"""Tests for data models (User, Song, Rating)."""

import pytest

from src.models.models import Rating, Song, User


class TestSong:
    """Tests for the Song model."""

    def test_create_song(self):
        song = Song("s1", "Test Song", "Test Artist", "Rock")
        assert song.song_id == "s1"
        assert song.title == "Test Song"
        assert song.artist == "Test Artist"
        assert song.genre == "Rock"

    def test_song_equality(self):
        song1 = Song("s1", "Song A", "Artist A", "Rock")
        song2 = Song("s1", "Song B", "Artist B", "Pop")
        song3 = Song("s2", "Song A", "Artist A", "Rock")
        assert song1 == song2  # Same ID
        assert song1 != song3  # Different ID

    def test_song_hash(self):
        song1 = Song("s1", "Song A", "Artist A")
        song2 = Song("s1", "Song B", "Artist B")
        assert hash(song1) == hash(song2)

    def test_song_metadata(self):
        song = Song("s1", "Test", "Artist", metadata={"album": "Greatest Hits"})
        assert song.metadata["album"] == "Greatest Hits"


class TestRating:
    """Tests for the Rating model."""

    def test_create_valid_rating(self):
        rating = Rating("u1", "s1", 4.5)
        assert rating.user_id == "u1"
        assert rating.song_id == "s1"
        assert rating.score == 4.5

    def test_rating_min_value(self):
        rating = Rating("u1", "s1", 1.0)
        assert rating.score == 1.0

    def test_rating_max_value(self):
        rating = Rating("u1", "s1", 5.0)
        assert rating.score == 5.0

    def test_rating_below_min_raises(self):
        with pytest.raises(ValueError, match="between 1.0 and 5.0"):
            Rating("u1", "s1", 0.5)

    def test_rating_above_max_raises(self):
        with pytest.raises(ValueError, match="between 1.0 and 5.0"):
            Rating("u1", "s1", 5.5)


class TestUser:
    """Tests for the User model."""

    def test_create_user(self):
        user = User("u1", "Alice")
        assert user.user_id == "u1"
        assert user.name == "Alice"
        assert user.ratings == []

    def test_add_rating(self):
        user = User("u1", "Alice")
        rating = user.add_rating("s1", 4.0)
        assert len(user.ratings) == 1
        assert rating.score == 4.0
        assert rating.user_id == "u1"
        assert rating.song_id == "s1"

    def test_add_rating_updates_existing(self):
        user = User("u1", "Alice")
        user.add_rating("s1", 3.0)
        user.add_rating("s1", 4.5)  # Update
        assert len(user.ratings) == 1
        assert user.ratings[0].score == 4.5

    def test_get_rating(self):
        user = User("u1", "Alice")
        user.add_rating("s1", 4.0)
        user.add_rating("s2", 3.0)
        rating = user.get_rating("s1")
        assert rating is not None
        assert rating.score == 4.0

    def test_get_rating_nonexistent(self):
        user = User("u1", "Alice")
        assert user.get_rating("s999") is None

    def test_get_rated_song_ids(self):
        user = User("u1", "Alice")
        user.add_rating("s1", 4.0)
        user.add_rating("s2", 3.0)
        ids = user.get_rated_song_ids()
        assert set(ids) == {"s1", "s2"}

    def test_user_equality(self):
        user1 = User("u1", "Alice")
        user2 = User("u1", "Bob")
        user3 = User("u2", "Alice")
        assert user1 == user2  # Same ID
        assert user1 != user3  # Different ID
