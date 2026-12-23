"""Check cache key normalization and itinerary role separation."""

from app.agent.course_state import Candidate
from app.services.course_candidate_batches import candidate_query_key


def test_query_keys_normalize_names_but_distinguish_categories_and_roles():
    first = Candidate(
        name=' Museum ', display_name='박물관', category='FOOD',
    )
    duplicate = Candidate(
        name='museum', display_name='박물관 본관', category='FOOD',
    )
    lunch = duplicate.model_copy(update={'meal': 'lunch'})

    assert candidate_query_key(first) == candidate_query_key(duplicate.model_copy(update={'display_name': '박물관'}))
    assert candidate_query_key(first) != candidate_query_key(duplicate)
    assert candidate_query_key(first.model_copy(update={'category': 'SPOT'})) == candidate_query_key(
        duplicate.model_copy(update={'category': 'SPOT'})
    )
    assert candidate_query_key(first) != candidate_query_key(lunch)
    assert candidate_query_key(first) != candidate_query_key(duplicate.model_copy(update={'category': 'CAFE'}))


def test_cafe_meal_does_not_reuse_an_optional_cafe_lookup() -> None:
    optional = Candidate(name='Baker', category='CAFE')
    lunch = Candidate(name='Baker', category='CAFE', meal='lunch', meal_menu='치킨 샌드위치')
    assert candidate_query_key(lunch) != candidate_query_key(optional)
