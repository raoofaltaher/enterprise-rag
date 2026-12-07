from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field

from ers.onyx_client import OnyxAuthError, OnyxError

DEFAULT_TOP_K = 10
MAX_TOP_K = 50


def _nonblank_query(value: str) -> str:
    query = value.strip()
    if not query:
        raise ValueError("Query must not be blank")
    return query


Query = Annotated[
    str, Field(strict=True, min_length=1, max_length=2048), AfterValidator(_nonblank_query)
]
TopK = Annotated[int, Field(strict=True, ge=1, le=MAX_TOP_K)]


class SearchRequest(BaseModel):
    query: Query
    top_k: TopK = DEFAULT_TOP_K


def onyx_error_detail(error: OnyxError) -> str:
    if isinstance(error, OnyxAuthError):
        return "Onyx rejected the personal access token. Check its value and permissions."
    return "Onyx search failed. Check that the Onyx service is healthy."
