"""Sample data for demonstrating and testing the recommendation system.

Provides a curated set of users, songs, and ratings that showcase the
collaborative filtering algorithm's ability to find patterns in user
preferences and generate meaningful recommendations.
"""

from __future__ import annotations

from typing import Tuple, List

from src.models.models import Rating, Song, User


def create_sample_songs() -> List[Song]:
    """Create a sample catalog of songs across various genres.

    Returns:
        List of Song objects representing a diverse music catalog.
    """
    return [
        Song("s01", "Bohemian Rhapsody", "Queen", "Rock"),
        Song("s02", "Stairway to Heaven", "Led Zeppelin", "Rock"),
        Song("s03", "Hotel California", "Eagles", "Rock"),
        Song("s04", "Imagine", "John Lennon", "Pop"),
        Song("s05", "Billie Jean", "Michael Jackson", "Pop"),
        Song("s06", "Like a Prayer", "Madonna", "Pop"),
        Song("s07", "So What", "Miles Davis", "Jazz"),
        Song("s08", "Take Five", "Dave Brubeck", "Jazz"),
        Song("s09", "My Favorite Things", "John Coltrane", "Jazz"),
        Song("s10", "Smells Like Teen Spirit", "Nirvana", "Grunge"),
        Song("s11", "Lose Yourself", "Eminem", "Hip-Hop"),
        Song("s12", "Juicy", "The Notorious B.I.G.", "Hip-Hop"),
        Song("s13", "Nuvole Bianche", "Ludovico Einaudi", "Classical"),
        Song("s14", "Clair de Lune", "Claude Debussy", "Classical"),
        Song("s15", "Get Lucky", "Daft Punk", "Electronic"),
        Song("s16", "Strobe", "Deadmau5", "Electronic"),
        Song("s17", "No Woman, No Cry", "Bob Marley", "Reggae"),
        Song("s18", "Redemption Song", "Bob Marley", "Reggae"),
        Song("s19", "Shape of You", "Ed Sheeran", "Pop"),
        Song("s20", "Blinding Lights", "The Weeknd", "Pop"),
    ]


def create_sample_users_and_ratings() -> Tuple[List[User], List[Rating]]:
    """Create sample users with diverse music taste profiles.

    The users are designed to demonstrate collaborative filtering:
    - Users 1 & 2 share rock/pop tastes → should get cross-recommendations
    - Users 3 & 4 share jazz/classical tastes → should get cross-recommendations
    - User 5 has eclectic tastes → bridges between clusters

    Returns:
        Tuple of (list of users, list of all ratings).
    """
    users = [
        User("u01", "Alice"),    # Rock & Pop enthusiast
        User("u02", "Bob"),      # Rock & Pop fan, similar to Alice
        User("u03", "Charlie"),  # Jazz & Classical lover
        User("u04", "Diana"),    # Jazz & Classical fan, similar to Charlie
        User("u05", "Eve"),      # Eclectic listener
        User("u06", "Frank"),    # Hip-Hop & Electronic fan
        User("u07", "Grace"),    # Pop lover
    ]

    # Alice: Loves rock and pop
    users[0].add_rating("s01", 5.0)  # Bohemian Rhapsody
    users[0].add_rating("s02", 4.5)  # Stairway to Heaven
    users[0].add_rating("s03", 4.0)  # Hotel California
    users[0].add_rating("s04", 4.5)  # Imagine
    users[0].add_rating("s05", 4.0)  # Billie Jean
    users[0].add_rating("s10", 3.5)  # Smells Like Teen Spirit
    users[0].add_rating("s19", 3.0)  # Shape of You

    # Bob: Similar to Alice (rock/pop), but slightly different
    users[1].add_rating("s01", 4.5)  # Bohemian Rhapsody
    users[1].add_rating("s02", 5.0)  # Stairway to Heaven
    users[1].add_rating("s03", 4.5)  # Hotel California
    users[1].add_rating("s04", 3.5)  # Imagine
    users[1].add_rating("s06", 3.0)  # Like a Prayer
    users[1].add_rating("s10", 4.0)  # Smells Like Teen Spirit
    users[1].add_rating("s20", 3.5)  # Blinding Lights

    # Charlie: Jazz and classical lover
    users[2].add_rating("s07", 5.0)  # So What
    users[2].add_rating("s08", 4.5)  # Take Five
    users[2].add_rating("s09", 4.0)  # My Favorite Things
    users[2].add_rating("s13", 4.5)  # Nuvole Bianche
    users[2].add_rating("s14", 5.0)  # Clair de Lune
    users[2].add_rating("s04", 3.0)  # Imagine

    # Diana: Similar to Charlie (jazz/classical)
    users[3].add_rating("s07", 4.5)  # So What
    users[3].add_rating("s08", 5.0)  # Take Five
    users[3].add_rating("s09", 4.5)  # My Favorite Things
    users[3].add_rating("s13", 4.0)  # Nuvole Bianche
    users[3].add_rating("s14", 4.5)  # Clair de Lune
    users[3].add_rating("s17", 3.5)  # No Woman, No Cry

    # Eve: Eclectic listener - bridges between groups
    users[4].add_rating("s01", 4.0)  # Bohemian Rhapsody
    users[4].add_rating("s07", 4.0)  # So What
    users[4].add_rating("s11", 3.5)  # Lose Yourself
    users[4].add_rating("s15", 4.0)  # Get Lucky
    users[4].add_rating("s17", 4.5)  # No Woman, No Cry
    users[4].add_rating("s19", 3.0)  # Shape of You

    # Frank: Hip-hop and electronic fan
    users[5].add_rating("s11", 5.0)  # Lose Yourself
    users[5].add_rating("s12", 4.5)  # Juicy
    users[5].add_rating("s15", 4.0)  # Get Lucky
    users[5].add_rating("s16", 4.5)  # Strobe
    users[5].add_rating("s05", 3.5)  # Billie Jean
    users[5].add_rating("s20", 3.0)  # Blinding Lights

    # Grace: Pop lover
    users[6].add_rating("s04", 5.0)  # Imagine
    users[6].add_rating("s05", 4.5)  # Billie Jean
    users[6].add_rating("s06", 4.0)  # Like a Prayer
    users[6].add_rating("s19", 5.0)  # Shape of You
    users[6].add_rating("s20", 4.5)  # Blinding Lights
    users[6].add_rating("s15", 3.5)  # Get Lucky

    # Collect all ratings
    all_ratings = []
    for user in users:
        all_ratings.extend(user.ratings)

    return users, all_ratings


def load_sample_data() -> Tuple[List[User], List[Song], List[Rating]]:
    """Load a complete sample dataset for the recommendation system.

    Returns:
        Tuple of (users, songs, ratings) ready to be used with the
        RecommendationEngine.
    """
    songs = create_sample_songs()
    users, ratings = create_sample_users_and_ratings()
    return users, songs, ratings
