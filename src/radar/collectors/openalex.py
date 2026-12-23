"""OpenAlex lookups used to attach citation counts to arXiv papers.

arXiv itself publishes no citation counts. Every arXiv paper has a DataCite DOI of the form
``10.48550/arXiv.<id>``, which OpenAlex indexes, so ``cited_by_count`` can be read per paper.
"""

from src.radar.http import NotFoundError, ThrottledClient

API = "https://api.openalex.org/works"


async def cited_by_count(
    client: ThrottledClient,
    arxiv_id: str,
    *,
    mailto: str | None = None,
    api_key: str | None = None,
) -> int | None:
    """Citation count for an arXiv paper, or ``None`` if OpenAlex does not know the paper."""
    params: dict[str, str] = {"select": "id,cited_by_count"}
    if mailto:
        params["mailto"] = mailto
    if api_key:  # optional: a free key raises OpenAlex's daily budget
        params["api_key"] = api_key
    try:
        data = await client.get_json(f"{API}/doi:10.48550/arXiv.{arxiv_id}", params=params)
    except NotFoundError:
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("cited_by_count")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None
