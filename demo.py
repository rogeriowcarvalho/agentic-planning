#!/usr/bin/env python3
"""Demo script for the AI Music Recommendation System.

This script demonstrates the collaborative filtering recommendation
algorithm by loading sample data, training the model, and generating
personalized recommendations for each user.
"""

from src.data.sample_data import load_sample_data
from src.engine.recommendation_engine import RecommendationEngine


def main() -> None:
    """Run the recommendation system demo."""
    print("=" * 70)
    print("  AI Music Recommendation System - Collaborative Filtering Demo")
    print("=" * 70)

    # Load sample data
    users, songs, ratings = load_sample_data()

    # Initialize and populate the engine
    engine = RecommendationEngine(min_common_items=1, max_neighbors=10)
    engine.add_songs(songs)
    engine.add_users(users)

    # Re-add ratings through the engine to ensure consistency
    for rating in ratings:
        engine.add_rating(rating.user_id, rating.song_id, rating.score)

    print(f"\nLoaded: {engine.song_count} songs, {engine.user_count} users, "
          f"{engine.rating_count} ratings")

    # Train the model
    engine.train()
    print("Model trained successfully!\n")

    # Generate recommendations for each user
    for user in users:
        print("-" * 70)
        print(f"\n🎵 Recommendations for {user.name} (ID: {user.user_id})")
        print(f"   Rated {len(user.ratings)} songs | Preferences: ", end="")

        # Show what they've rated highly
        top_rated = sorted(user.ratings, key=lambda r: r.score, reverse=True)[:3]
        liked = [f"{engine.get_song(r.song_id).title} ({r.score}⭐)"
                 for r in top_rated if engine.get_song(r.song_id)]
        print(", ".join(liked))

        recommendations = engine.get_recommendations(user.user_id, n=5)

        if recommendations:
            print(f"\n   Top {len(recommendations)} recommended songs:")
            for i, (song, predicted_rating) in enumerate(recommendations, 1):
                print(f"   {i}. {song.title} by {song.artist} "
                      f"[{song.genre}] — predicted: {predicted_rating:.2f}⭐")
        else:
            print("\n   No recommendations available (not enough data)")

        # Show similar users
        similar_users = engine.get_similar_users(user.user_id, n=3)
        if similar_users:
            print(f"\n   Similar users: ", end="")
            similar_str = [f"{u.name} ({sim:.2f})" for u, sim in similar_users]
            print(", ".join(similar_str))
        print()

    # Demo: Predict a specific rating
    print("-" * 70)
    print("\n📊 Rating Prediction Demo:")
    target_user = "u01"  # Alice
    target_song = "s06"  # Like a Prayer
    predicted = engine.predict_rating(target_user, target_song)
    song = engine.get_song(target_song)
    user = engine.get_user(target_user)
    if predicted and song and user:
        print(f"   Predicted rating for {user.name} on '{song.title}' "
              f"by {song.artist}: {predicted:.2f}⭐")

    print("\n" + "=" * 70)
    print("  Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
