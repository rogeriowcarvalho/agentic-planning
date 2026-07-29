"""Collaborative filtering algorithm for music recommendations.

This module implements user-based collaborative filtering, which recommends
songs to a user based on the preferences of similar users. The algorithm:

1. Builds a user-item rating matrix from all user ratings.
2. Computes similarity between users using cosine similarity.
3. Predicts ratings for unrated songs based on weighted averages of
   similar users' ratings.
4. Returns the top-N songs with the highest predicted ratings.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

from src.models.models import Rating, Song, User


class CollaborativeFilter:
    """User-based collaborative filtering recommendation algorithm.

    This implementation uses cosine similarity to find similar users and
    predicts ratings for unrated items based on the weighted average of
    similar users' ratings.

    Attributes:
        min_common_items: Minimum number of commonly rated items required
            to consider two users as comparable.
        max_neighbors: Maximum number of similar users to consider when
            predicting ratings.
    """

    def __init__(
        self,
        min_common_items: int = 1,
        max_neighbors: int = 20,
    ) -> None:
        """Initialize the collaborative filter.

        Args:
            min_common_items: Minimum number of commonly rated items required
                to consider two users as comparable. Must be >= 1.
            max_neighbors: Maximum number of similar users (neighbors) to
                consider when predicting ratings.
        """
        if min_common_items < 1:
            raise ValueError("min_common_items must be >= 1")
        if max_neighbors < 1:
            raise ValueError("max_neighbors must be >= 1")

        self.min_common_items = min_common_items
        self.max_neighbors = max_neighbors

        # Internal data structures
        self._user_ratings: Dict[str, Dict[str, float]] = {}
        self._user_means: Dict[str, float] = {}
        self._all_song_ids: Set[str] = set()

    def fit(self, ratings: List[Rating]) -> None:
        """Build the internal rating matrix from a list of ratings.

        This must be called before making predictions. It constructs the
        user-item matrix and precomputes user mean ratings for
        mean-centered predictions.

        Args:
            ratings: List of Rating objects representing all known ratings.
        """
        self._user_ratings.clear()
        self._user_means.clear()
        self._all_song_ids.clear()

        for rating in ratings:
            if rating.user_id not in self._user_ratings:
                self._user_ratings[rating.user_id] = {}
            self._user_ratings[rating.user_id][rating.song_id] = rating.score
            self._all_song_ids.add(rating.song_id)

        # Precompute mean ratings for each user (used for mean-centered approach)
        for user_id, user_item_ratings in self._user_ratings.items():
            if user_item_ratings:
                self._user_means[user_id] = sum(user_item_ratings.values()) / len(
                    user_item_ratings
                )
            else:
                self._user_means[user_id] = 0.0

    def compute_similarity(self, user_a_id: str, user_b_id: str) -> float:
        """Compute cosine similarity between two users based on their ratings.

        Uses mean-centered ratings (adjusted cosine similarity) to account
        for differences in rating scales between users.

        Args:
            user_a_id: ID of the first user.
            user_b_id: ID of the second user.

        Returns:
            Similarity score between -1.0 and 1.0, where:
            - 1.0 means perfectly similar rating patterns
            - 0.0 means no correlation
            - -1.0 means perfectly opposite rating patterns

        Raises:
            ValueError: If either user has no ratings in the system.
        """
        ratings_a = self._user_ratings.get(user_a_id, {})
        ratings_b = self._user_ratings.get(user_b_id, {})

        if not ratings_a or not ratings_b:
            return 0.0

        # Find commonly rated items
        common_items = set(ratings_a.keys()) & set(ratings_b.keys())

        if len(common_items) < self.min_common_items:
            return 0.0

        mean_a = self._user_means.get(user_a_id, 0.0)
        mean_b = self._user_means.get(user_b_id, 0.0)

        # Compute adjusted cosine similarity (mean-centered)
        numerator = 0.0
        sum_sq_a = 0.0
        sum_sq_b = 0.0

        for item in common_items:
            diff_a = ratings_a[item] - mean_a
            diff_b = ratings_b[item] - mean_b
            numerator += diff_a * diff_b
            sum_sq_a += diff_a * diff_a
            sum_sq_b += diff_b * diff_b

        denominator = math.sqrt(sum_sq_a) * math.sqrt(sum_sq_b)

        if denominator == 0.0:
            return 0.0

        return numerator / denominator

    def find_similar_users(
        self, target_user_id: str, n: Optional[int] = None
    ) -> List[Tuple[str, float]]:
        """Find the most similar users to a target user.

        Args:
            target_user_id: ID of the user to find neighbors for.
            n: Maximum number of similar users to return. Defaults to
                self.max_neighbors.

        Returns:
            List of (user_id, similarity_score) tuples, sorted by
            similarity in descending order. Only users with positive
            similarity are included.
        """
        if n is None:
            n = self.max_neighbors

        similarities = []
        for other_user_id in self._user_ratings:
            if other_user_id == target_user_id:
                continue
            sim = self.compute_similarity(target_user_id, other_user_id)
            if sim > 0:
                similarities.append((other_user_id, sim))

        # Sort by similarity score descending
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:n]

    def predict_rating(self, user_id: str, song_id: str) -> Optional[float]:
        """Predict a user's rating for a song they haven't rated.

        Uses a weighted average of similar users' ratings, adjusted by
        user mean ratings (mean-centered prediction).

        The formula is:
            pred(u, i) = mean(u) + sum(sim(u,v) * (r(v,i) - mean(v))) / sum(|sim(u,v)|)

        Args:
            user_id: ID of the user to predict for.
            song_id: ID of the song to predict the rating of.

        Returns:
            Predicted rating score, clamped to [1.0, 5.0], or None if
            prediction cannot be made (no similar users rated this song).
        """
        if user_id not in self._user_ratings:
            return None

        # If user already rated this song, return the actual rating
        if song_id in self._user_ratings[user_id]:
            return self._user_ratings[user_id][song_id]

        similar_users = self.find_similar_users(user_id)
        if not similar_users:
            return None

        user_mean = self._user_means.get(user_id, 0.0)
        weighted_sum = 0.0
        sim_sum = 0.0

        for neighbor_id, similarity in similar_users:
            neighbor_ratings = self._user_ratings.get(neighbor_id, {})
            if song_id in neighbor_ratings:
                neighbor_mean = self._user_means.get(neighbor_id, 0.0)
                weighted_sum += similarity * (
                    neighbor_ratings[song_id] - neighbor_mean
                )
                sim_sum += abs(similarity)

        if sim_sum == 0.0:
            return None

        predicted = user_mean + (weighted_sum / sim_sum)

        # Clamp to valid rating range
        return max(1.0, min(5.0, predicted))

    def recommend(
        self,
        user_id: str,
        n: int = 10,
        exclude_rated: bool = True,
    ) -> List[Tuple[str, float]]:
        """Generate top-N song recommendations for a user.

        Args:
            user_id: ID of the user to generate recommendations for.
            n: Number of recommendations to return.
            exclude_rated: If True, exclude songs the user has already rated.

        Returns:
            List of (song_id, predicted_rating) tuples, sorted by
            predicted rating in descending order.
        """
        if user_id not in self._user_ratings:
            return []

        rated_songs = set(self._user_ratings[user_id].keys())

        candidates = self._all_song_ids
        if exclude_rated:
            candidates = candidates - rated_songs

        predictions = []
        for song_id in candidates:
            predicted = self.predict_rating(user_id, song_id)
            if predicted is not None:
                predictions.append((song_id, predicted))

        # Sort by predicted rating descending
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]

    def get_user_rating_count(self, user_id: str) -> int:
        """Get the number of ratings a user has submitted.

        Args:
            user_id: ID of the user.

        Returns:
            Number of ratings.
        """
        return len(self._user_ratings.get(user_id, {}))

    def get_song_rating_count(self, song_id: str) -> int:
        """Get the number of ratings a song has received.

        Args:
            song_id: ID of the song.

        Returns:
            Number of ratings.
        """
        count = 0
        for user_ratings in self._user_ratings.values():
            if song_id in user_ratings:
                count += 1
        return count
