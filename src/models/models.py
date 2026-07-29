"""Core data models for users, songs, and ratings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Song:
    """Represents a song in the music database.

    Attributes:
        song_id: Unique identifier for the song.
        title: Title of the song.
        artist: Artist who performed the song.
        genre: Genre classification of the song.
        metadata: Additional metadata (e.g., album, year, duration).
    """

    song_id: str
    title: str
    artist: str
    genre: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash(self.song_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Song):
            return NotImplemented
        return self.song_id == other.song_id

    def __repr__(self) -> str:
        return f"Song(id={self.song_id!r}, title={self.title!r}, artist={self.artist!r})"


@dataclass
class Rating:
    """Represents a user's rating for a song.

    Attributes:
        user_id: ID of the user who gave the rating.
        song_id: ID of the song being rated.
        score: Rating score (typically 1.0 to 5.0).
    """

    user_id: str
    song_id: str
    score: float

    def __post_init__(self) -> None:
        if not (1.0 <= self.score <= 5.0):
            raise ValueError(
                f"Rating score must be between 1.0 and 5.0, got {self.score}"
            )

    def __repr__(self) -> str:
        return f"Rating(user={self.user_id!r}, song={self.song_id!r}, score={self.score})"


@dataclass
class User:
    """Represents a user profile in the recommendation system.

    Attributes:
        user_id: Unique identifier for the user.
        name: Display name of the user.
        preferences: Dictionary of user preferences (e.g., favorite genres).
        ratings: List of ratings the user has given.
    """

    user_id: str
    name: str
    preferences: Dict[str, str] = field(default_factory=dict)
    ratings: List[Rating] = field(default_factory=list)

    def add_rating(self, song_id: str, score: float) -> Rating:
        """Add a rating for a song.

        Args:
            song_id: The ID of the song to rate.
            score: The rating score (1.0 to 5.0).

        Returns:
            The created Rating object.
        """
        rating = Rating(user_id=self.user_id, song_id=song_id, score=score)
        # Update existing rating if one exists for this song
        for i, existing in enumerate(self.ratings):
            if existing.song_id == song_id:
                self.ratings[i] = rating
                return rating
        self.ratings.append(rating)
        return rating

    def get_rating(self, song_id: str) -> Optional[Rating]:
        """Get the user's rating for a specific song.

        Args:
            song_id: The ID of the song.

        Returns:
            The Rating object if found, None otherwise.
        """
        for rating in self.ratings:
            if rating.song_id == song_id:
                return rating
        return None

    def get_rated_song_ids(self) -> List[str]:
        """Get a list of song IDs that this user has rated.

        Returns:
            List of song IDs.
        """
        return [r.song_id for r in self.ratings]

    def __hash__(self) -> int:
        return hash(self.user_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, User):
            return NotImplemented
        return self.user_id == other.user_id

    def __repr__(self) -> str:
        return f"User(id={self.user_id!r}, name={self.name!r}, ratings={len(self.ratings)})"
