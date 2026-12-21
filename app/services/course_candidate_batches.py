"""Build normalized query keys for proposed places."""

from typing import Protocol

type CandidateQueryKey = tuple[str, str, str, str]
type ScopedCandidateQueryKey = tuple[str, str, CandidateQueryKey]


class ProposedCandidate(Protocol):
    """Place identity fields used by the request-local query cache."""

    name: str
    display_name: str
    meal: str
    category: str


def candidate_query_key(candidate: ProposedCandidate) -> CandidateQueryKey:
    """Build the existing request-local candidate identity key.

    Args:
        candidate: Model proposal containing a search name, meal role and category.
    Returns:
        A lookup key including the second search label for food and cafés.
    """
    return (
        candidate.name.strip().casefold(),
        candidate.meal,
        candidate.category,
        candidate.display_name.strip().casefold() if candidate.category in {'FOOD', 'CAFE'} else '',
    )
