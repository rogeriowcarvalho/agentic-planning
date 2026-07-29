"""High-level recommendation engine that orchestrates the recommendation pipeline.

This module provides the main interface for the recommendation system,
handling user management, song catalog management, rating ingestion,
and recommendation generation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.engine.collaborative_filter import CollaborativeFilter
from src.models.models import Rating, Song, User


class RecommendationEngine:
    """Main recommendation engine that manages users, songs, and recommendations.

    This class serves as the primary API for the recommendation system.
    It manages the song catalog, user profiles, and delegates recommendation
    generation to the collaborative filtering algorithm.

    Example usage:
        engine = RecommendationEngine()
        engine.add_song(Song("s1", "Bohemian Rhapsody", "Queen", "Rock"))
        engine.add_user(User("u1", "Alice"))
        engine.add_rating("u1", "s1", 5.0)
        engine.train()
        recommendations = engine.get_recommendations("u1", n=5)
    """

    def __init__(
        self,
        min_common_items: int = 1,
        max_neighbors: int = 20,
    ) -> None:
        """Initialize the recommendation engine.

        Args:
            min_common_items: Minimum number of commonly rated items for
                user similarity comparison.
            max_neighbors: Maximum number of similar users to consider.
        """
        self._songs: Dict[str, Song] = {}
        self._users: Dict[str, User] = {}
        self._all_ratings: List[Rating] = []
        self._filter = CollaborativeFilter(
            min_common_items=min_common_items,
            max_neighbors=max_neighbors,
        )
        self._is_trained = False

    # ── Song catalog management ──────────────────────────────────────

    def add_song(self, song: Song) -> None:
        """Add a song to the catalog.

        Args:
            song: Song object to add.
        """
        self._songs[song.song_id] = song
        self._is_trained = False

    def add_songs(self, songs: List[Song]) -> None:
        """Add multiple songs to the catalog.

        Args:
            songs: List of Song objects to add.
        """
        for song in songs:
            self.add_song(song)

    def get_song(self, song_id: str) -> Optional[Song]:
        """Get a song by its ID.

        Args:
            song_id: The song's unique identifier.

        Returns:
            Song object if found, None otherwise.
        """
        return self._songs.get(song_id)

    def get_all_songs(self) -> List[Song]:
        """Get all songs in the catalog.

        Returns:
            List of all Song objects.
        """
        return list(self._songs.values())

    # ── User management ──────────────────────────────────────────────

    def add_user(self, user: User) -> None:
        """Add a user to the system.

        Args:
            user: User object to add. Any existing ratings on the user
                will be imported.
        """
        self._users[user.user_id] = user
        # Import any existing ratings from the user object
        for rating in user.ratings:
            if rating not in self._all_ratings:
                self._all_ratings.append(rating)
        self._is_trained = False

    def add_users(self, users: List[User]) -> None:
        """Add multiple users to the system.

        Args:
            users: List of User objects to add.
        """
        for user in users:
            self.add_user(user)

    def get_user(self, user_id: str) -> Optional[User]:
        """Get a user by their ID.

        Args:
            user_id: The user's unique identifier.

        Returns:
            User object if found, None otherwise.
        """
        return self._users.get(user_id)

    def get_all_users(self) -> List[User]:
        """Get all users in the system.

        Returns:
            List of all User objects.
        """
        return list(self._users.values())

    # ── Rating management ────────────────────────────────────────────

    def add_rating(self, user_id: str, song_id: str, score: float) -> Rating:
        """Add or update a rating for a user-song pair.

        Args:
            user_id: ID of the user giving the rating.
            song_id: ID of the song being rated.
            score: Rating score (1.0 to 5.0).

        Returns:
            The created Rating object.

        Raises:
            ValueError: If the user or song doesn't exist in the system,
                or if the score is out of range.
        """
        if user_id not in self._users:
            raise ValueError(f"User '{user_id}' not found. Add the user first.")
        if song_id not in self._songs:
            raise ValueError(f"Song '{song_id}' not found. Add the song first.")

        user = self._users[user_id]
        rating = user.add_rating(song_id, score)

        # Update the global ratings list (remove old rating for this pair if any)
        self._all_ratings = [
            r
            for r in self._all_ratings
            if not (r.user_id == user_id and r.song_id == song_id)
        ]
        self._all_ratings.append(rating)
        self._is_trained = False
        return rating

    def get_all_ratings(self) -> List[Rating]:
        """Get all ratings in the system.

        Returns:
            List of all Rating objects.
        """
        return list(self._all_ratings)

    # ── Training and recommendations ─────────────────────────────────

    def train(self) -> None:
        """Train the recommendation model on all current ratings.

        This must be called after adding ratings and before requesting
        recommendations. The model is automatically invalidated when
        new ratings are added.
        """
        self._filter.fit(self._all_ratings)
        self._is_trained = True

    def get_recommendations(
        self,
        user_id: str,
        n: int = 10,
        exclude_rated: bool = True,
    ) -> List[Tuple[Song, float]]:
        """Get personalized song recommendations for a user.

        Args:
            user_id: ID of the user to generate recommendations for.
            n: Number of recommendations to return.
            exclude_rated: If True, exclude songs the user has already rated.

        Returns:
            List of (Song, predicted_rating) tuples, sorted by predicted
            rating in descending order.

        Raises:
            ValueError: If the user doesn't exist.
            RuntimeError: If the model hasn't been trained yet.
        """
        if user_id not in self._users:
            raise ValueError(f"User '{user_id}' not found.")
        if not self._is_trained:
            raise RuntimeError(
                "Model has not been trained. Call train() before getting recommendations."
            )

        raw_recommendations = self._filter.recommend(
            user_id, n=n, exclude_rated=exclude_rated
        )

        # Resolve song IDs to Song objects
        results = []
        for song_id, predicted_rating in raw_recommendations:
            song = self._songs.get(song_id)
            if song:
                results.append((song, predicted_rating))

        return results

    def get_similar_users(
        self, user_id: str, n: int = 5
    ) -> List[Tuple[User, float]]:
        """Find users with similar music tastes.

        Args:
            user_id: ID of the target user.
            n: Maximum number of similar users to return.

        Returns:
            List of (User, similarity_score) tuples, sorted by similarity
            in descending order.

        Raises:
            ValueError: If the user doesn't exist.
            RuntimeError: If the model hasn't been trained yet.
        """
        if user_id not in self._users:
            raise ValueError(f"User '{user_id}' not found.")
        if not self._is_trained:
            raise RuntimeError(
                "Model has not been trained. Call train() before finding similar users."
            )

        similar = self._filter.find_similar_users(user_id, n=n)
        results = []
        for other_user_id, similarity in similar:
            user = self._users.get(other_user_id)
            if user:
                results.append((user, similarity))
        return results

    def predict_rating(self, user_id: str, song_id: str) -> Optional[float]:
        """Predict how a user would rate a specific song.

        Args:
            user_id: ID of the user.
            song_id: ID of the song.

        Returns:
            Predicted rating (1.0-5.0), or None if prediction cannot be made.

        Raises:
            RuntimeError: If the model hasn't been trained yet.
        """
        if not self._is_trained:
            raise RuntimeError(
                "Model has not been trained. Call train() before predicting ratings."
            )
        return self._filter.predict_rating(user_id, song_id)

    @property
    def is_trained(self) -> bool:
        """Whether the model has been trained on current data."""
        return self._is_trained

    @property
    def song_count(self) -> int:
        """Number of songs in the catalog."""
        return len(self._songs)

    @property
    def user_count(self) -> int:
        """Number of users in the system."""
        return len(self._users)

    @property
    def rating_count(self) -> int:
        """Number of ratings in the system."""
        return len(self._all_ratings)
