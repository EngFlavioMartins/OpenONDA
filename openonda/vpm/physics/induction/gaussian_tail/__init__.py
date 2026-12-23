"""Bounds on the image rows that the slab image field sums in closed form.

docs/theory/vpm.md gives the derivation.
"""

from .error_bounds import (
    PreparedTailSource,
    QueryTailBound,
    SourceValueMismatchError,
    prepare_tail_source,
    query_tail_bound,
    validate_source_values,
)

__all__ = [
    "PreparedTailSource",
    "QueryTailBound",
    "SourceValueMismatchError",
    "prepare_tail_source",
    "query_tail_bound",
    "validate_source_values",
]
