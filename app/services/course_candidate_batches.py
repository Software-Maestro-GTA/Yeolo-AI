"""Build normalized query keys for proposed places."""

from typing import Protocol

type CandidateQueryKey = tuple[str, str, str, str]
type ScopedCandidateQueryKey = tuple[str, CandidateQueryKey]


class ProposedCandidate(Protocol):
    """Place identity fields used by the request-local query cache."""

    name: str
    english_name: str
    meal: str
    category: str


def candidate_query_key(candidate: ProposedCandidate) -> CandidateQueryKey:
    """Build the existing request-local candidate identity key.

    Args:
        candidate: Model proposal containing names, meal role, and category.
    Returns:
        A lookup key that distinguishes corrected proposal categories.
    """
    return (
        candidate.name.strip().casefold(),
        candidate.english_name.strip().casefold(),
        candidate.meal,
        candidate.category.strip().casefold().replace(" ", "_"),
    )
