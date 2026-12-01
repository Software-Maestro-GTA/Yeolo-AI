"""Check cache key normalization and itinerary role separation."""

from app.agent.course_state import Candidate
from app.services.course_candidate_batches import candidate_query_key


def test_query_keys_normalize_names_and_categories_but_distinguish_roles():
    first = Candidate(
        name=' Museum ', english_name='MUSEUM', category='Tourist Attraction',
    )
    duplicate = Candidate(
        name='museum', english_name=' museum ', category='tourist_attraction',
    )
    lunch = duplicate.model_copy(update={'meal': 'lunch'})

    assert candidate_query_key(first) == candidate_query_key(duplicate)
    assert candidate_query_key(first) != candidate_query_key(lunch)
