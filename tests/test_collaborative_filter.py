"""Tests for the collaborative filtering algorithm."""

import pytest

from src.engine.collaborative_filter import CollaborativeFilter
from src.models.models import Rating


class TestCollaborativeFilterInit:
    """Tests for CollaborativeFilter initialization."""

    def test_default_init(self):
        cf = CollaborativeFilter()
        assert cf.min_common_items == 1
        assert cf.max_neighbors == 20

    def test_custom_init(self):
        cf = CollaborativeFilter(min_common_items=3, max_neighbors=10)
        assert cf.min_common_items == 3
        assert cf.max_neighbors == 10

    def test_invalid_min_common_items(self):
        with pytest.raises(ValueError):
            CollaborativeFilter(min_common_items=0)

    def test_invalid_max_neighbors(self):
        with pytest.raises(ValueError):
            CollaborativeFilter(max_neighbors=0)


class TestCollaborativeFilterSimilarity:
    """Tests for user similarity computation."""

    def setup_method(self):
        """Set up a collaborative filter with test data.

        User A and B have correlated taste patterns (both rate s1 highest,
        s2 lowest), while User C has the opposite pattern. User D has no
        overlap with A.
        """
        self.cf = CollaborativeFilter(min_common_items=1)
        self.ratings = [
            # User A: rates s1 high, s2 low, s3 mid → clear variance
            Rating("uA", "s1", 5.0),
            Rating("uA", "s2", 2.0),
            Rating("uA", "s3", 3.5),
            # User B: same pattern as A (s1 high, s2 low, s3 mid)
            Rating("uB", "s1", 4.5),
            Rating("uB", "s2", 1.5),
            Rating("uB", "s3", 3.0),
            # User C: opposite pattern from A (s1 low, s2 high, s3 mid)
            Rating("uC", "s1", 1.0),
            Rating("uC", "s2", 5.0),
            Rating("uC", "s3", 3.0),
            # User D: no overlap with A
            Rating("uD", "s4", 5.0),
            Rating("uD", "s5", 4.0),
        ]
        self.cf.fit(self.ratings)

    def test_similar_users_high_similarity(self):
        """Users with similar rating patterns should have high similarity."""
        sim = self.cf.compute_similarity("uA", "uB")
        assert sim > 0.5  # Should be highly similar

    def test_opposite_users_negative_similarity(self):
        """Users with opposite rating patterns should have negative similarity."""
        sim = self.cf.compute_similarity("uA", "uC")
        assert sim < 0  # Should be negatively correlated

    def test_no_overlap_zero_similarity(self):
        """Users with no common ratings should have zero similarity."""
        sim = self.cf.compute_similarity("uA", "uD")
        assert sim == 0.0

    def test_self_similarity_not_computed(self):
        """find_similar_users should not include the user themselves."""
        similar = self.cf.find_similar_users("uA")
        user_ids = [uid for uid, _ in similar]
        assert "uA" not in user_ids

    def test_similarity_is_symmetric(self):
        """Similarity should be the same regardless of order."""
        sim_ab = self.cf.compute_similarity("uA", "uB")
        sim_ba = self.cf.compute_similarity("uB", "uA")
        assert abs(sim_ab - sim_ba) < 1e-10

    def test_unknown_user_zero_similarity(self):
        """Unknown users should return zero similarity."""
        sim = self.cf.compute_similarity("uA", "unknown")
        assert sim == 0.0

    def test_min_common_items_filter(self):
        """Similarity should be 0 when common items < min_common_items."""
        cf = CollaborativeFilter(min_common_items=10)
        cf.fit(self.ratings)
        sim = cf.compute_similarity("uA", "uB")
        assert sim == 0.0  # Only 3 common items, need 10


class TestCollaborativeFilterRecommendations:
    """Tests for the recommendation generation."""

    def setup_method(self):
        """Set up a collaborative filter with test data for recommendations.

        Users A and B share a correlated pattern on common items (s1-s3),
        so B's additional ratings (s4, s5) should be predictable for A.
        """
        self.cf = CollaborativeFilter(min_common_items=1)
        self.ratings = [
            # User A and B have correlated tastes with clear variance
            Rating("uA", "s1", 5.0),
            Rating("uA", "s2", 2.0),
            Rating("uA", "s3", 4.0),
            Rating("uB", "s1", 4.5),
            Rating("uB", "s2", 1.5),
            Rating("uB", "s3", 3.5),
            # User B also rated s4 and s5 (these should be recommended to A)
            Rating("uB", "s4", 4.0),
            Rating("uB", "s5", 2.0),
        ]
        self.cf.fit(self.ratings)

    def test_recommend_returns_unrated_songs(self):
        """Recommendations should only include songs the user hasn't rated."""
        recs = self.cf.recommend("uA", n=10, exclude_rated=True)
        rec_song_ids = {song_id for song_id, _ in recs}
        rated_song_ids = {"s1", "s2", "s3"}
        assert rec_song_ids.isdisjoint(rated_song_ids)

    def test_recommend_includes_rated_when_flag_false(self):
        """When exclude_rated=False, recommendations can include rated songs."""
        recs = self.cf.recommend("uA", n=10, exclude_rated=False)
        rec_song_ids = {song_id for song_id, _ in recs}
        assert len(rec_song_ids) > 0

    def test_recommend_sorted_by_predicted_rating(self):
        """Recommendations should be sorted by predicted rating descending."""
        recs = self.cf.recommend("uA", n=10)
        ratings_list = [rating for _, rating in recs]
        assert ratings_list == sorted(ratings_list, reverse=True)

    def test_recommend_respects_n_limit(self):
        """Should return at most n recommendations."""
        recs = self.cf.recommend("uA", n=1)
        assert len(recs) <= 1

    def test_recommend_higher_rated_songs_first(self):
        """Songs that similar users rated highly should be recommended first."""
        recs = self.cf.recommend("uA", n=5)
        if len(recs) >= 2:
            # s4 (rated 4.0 by Bob) should be recommended higher than s5 (rated 2.0)
            rec_ids = [song_id for song_id, _ in recs]
            if "s4" in rec_ids and "s5" in rec_ids:
                assert rec_ids.index("s4") < rec_ids.index("s5")

    def test_recommend_unknown_user_returns_empty(self):
        """Unknown users should get empty recommendations."""
        recs = self.cf.recommend("unknown", n=10)
        assert recs == []

    def test_predict_rating_within_bounds(self):
        """Predicted ratings should be within [1.0, 5.0]."""
        pred = self.cf.predict_rating("uA", "s4")
        assert pred is not None
        assert 1.0 <= pred <= 5.0

    def test_predict_already_rated_returns_actual(self):
        """Predicting a rating for an already-rated song returns the actual rating."""
        pred = self.cf.predict_rating("uA", "s1")
        assert pred == 5.0

    def test_predict_no_data_returns_none(self):
        """Prediction for unknown user should return None."""
        pred = self.cf.predict_rating("unknown", "s1")
        assert pred is None


class TestCollaborativeFilterEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_ratings(self):
        """Filter should handle empty rating list."""
        cf = CollaborativeFilter()
        cf.fit([])
        recs = cf.recommend("u1", n=5)
        assert recs == []

    def test_single_user(self):
        """Filter should handle a single user (no neighbors possible)."""
        cf = CollaborativeFilter()
        cf.fit([Rating("u1", "s1", 5.0)])
        recs = cf.recommend("u1", n=5)
        assert recs == []

    def test_identical_ratings(self):
        """Users with identical ratings should have similarity of 0 (no variance)."""
        cf = CollaborativeFilter()
        cf.fit([
            Rating("u1", "s1", 3.0),
            Rating("u1", "s2", 3.0),
            Rating("u2", "s1", 3.0),
            Rating("u2", "s2", 3.0),
        ])
        # When all ratings are the same, mean-centered values are all 0
        sim = cf.compute_similarity("u1", "u2")
        assert sim == 0.0

    def test_refit_clears_old_data(self):
        """Calling fit() again should replace old data, not append."""
        cf = CollaborativeFilter()
        cf.fit([Rating("u1", "s1", 5.0)])
        cf.fit([Rating("u2", "s2", 4.0)])
        assert cf.get_user_rating_count("u1") == 0
        assert cf.get_user_rating_count("u2") == 1

    def test_song_rating_count(self):
        """Song rating count should reflect how many users rated it."""
        cf = CollaborativeFilter()
        cf.fit([
            Rating("u1", "s1", 5.0),
            Rating("u2", "s1", 4.0),
            Rating("u3", "s1", 3.0),
            Rating("u1", "s2", 4.0),
        ])
        assert cf.get_song_rating_count("s1") == 3
        assert cf.get_song_rating_count("s2") == 1
        assert cf.get_song_rating_count("s99") == 0
