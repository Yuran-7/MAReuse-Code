from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Tuple

try:
    import aiohttp
except ModuleNotFoundError as exc:  # pragma: no cover
    aiohttp = None
    _aiohttp_import_error = exc
else:
    _aiohttp_import_error = None

try:
    import wikipedia
except ModuleNotFoundError as exc:  # pragma: no cover
    wikipedia = None
    _wikipedia_import_error = exc
else:
    _wikipedia_import_error = None


WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_TIMEOUT = aiohttp.ClientTimeout(total=30, connect=10, sock_read=20) if aiohttp else None
INSTALL_MESSAGE = "Install dependencies with: pip install wikipedia aiohttp"


def _ensure_dependencies() -> None:
    missing = []
    if wikipedia is None:
        missing.append("wikipedia")
    if aiohttp is None:
        missing.append("aiohttp")
    if missing:
        raise RuntimeError(
            f"Missing wiki search dependencies: {', '.join(missing)}. {INSTALL_MESSAGE}"
        ) from (_wikipedia_import_error or _aiohttp_import_error)


async def fetch_summary(session: "aiohttp.ClientSession", title: str) -> str:
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "true",
        "exintro": "true",
        "titles": title,
        "format": "json",
    }
    try:
        async with session.get(WIKI_API_URL, params=params) as resp:
            if resp.status != 200:
                return ""
            data = await resp.json(content_type=None)
            pages = data.get("query", {}).get("pages", {})
            for _, page_data in pages.items():
                return page_data.get("extract", "")
            return ""
    except Exception:
        return ""


async def get_wikipedia_summary(title: str) -> str:
    _ensure_dependencies()
    try:
        wikipedia.set_lang("en")
        return wikipedia.summary(title)
    except wikipedia.exceptions.DisambiguationError as exc:
        return await get_wikipedia_summary(exc.options[0])
    except wikipedia.exceptions.PageError:
        return ""
    except Exception:
        return ""


async def search_wiki_api(query: str, session: "aiohttp.ClientSession") -> str:
    detail = await search_wiki_api_with_details(query, session)
    return format_wiki_search_detail(detail)


async def search_wiki_api_with_details(
    query: str,
    session: "aiohttp.ClientSession",
) -> Dict[str, Any]:
    detail: Dict[str, Any] = {
        "query": query,
        "results": [],
        "error": "",
    }
    search_params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": 2,
        "formatversion": "2",
    }
    try:
        async with session.get(WIKI_API_URL, params=search_params) as resp:
            if resp.status != 200:
                detail["error"] = f"search request returned HTTP {resp.status}"
                return detail
            data = await resp.json(content_type=None)
            results = data.get("query", {}).get("search", [])
            for result in results:
                title = result.get("title", "")
                if not title:
                    continue
                summary = await fetch_summary(session, title)
                detail["results"].append(
                    {
                        "title": title,
                        "summary": summary,
                    }
                )
            return detail
    except Exception as exc:
        detail["error"] = f"{type(exc).__name__}: {exc}"
        return detail


def format_wiki_search_detail(detail: Dict[str, Any]) -> str:
    ret = ""
    for result in detail.get("results", []):
        title = result.get("title", "")
        summary = result.get("summary", "")
        if not title:
            continue
        ret += f"The summary of {title} in Wikipedia is: {summary}\n"
    return ret


async def search_wiki_main(queries):
    _ensure_dependencies()
    headers = {
        "Accept": "application/json",
        "User-Agent": "MAReuse/1.0 (research evaluation)",
    }
    try:
        async with aiohttp.ClientSession(
            headers=headers,
            timeout=WIKI_TIMEOUT,
            trust_env=True,
        ) as session:
            tasks = [search_wiki_api(query, session) for query in queries]
            results = await asyncio.gather(*tasks, return_exceptions=True)
    except Exception:
        return ["" for _ in queries]

    normalized_results = []
    for result in results:
        normalized_results.append("" if isinstance(result, Exception) else result)
    return normalized_results


async def search_wiki_main_with_details(queries) -> Tuple[List[str], List[Dict[str, Any]]]:
    _ensure_dependencies()
    headers = {
        "Accept": "application/json",
        "User-Agent": "MAReuse/1.0 (research evaluation)",
    }
    try:
        async with aiohttp.ClientSession(
            headers=headers,
            timeout=WIKI_TIMEOUT,
            trust_env=True,
        ) as session:
            tasks = [search_wiki_api_with_details(query, session) for query in queries]
            results = await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as exc:
        details = [
            {
                "query": query,
                "results": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
            for query in queries
        ]
        return ["" for _ in queries], details

    details = []
    normalized_results = []
    for query, result in zip(queries, results):
        if isinstance(result, Exception):
            detail = {
                "query": query,
                "results": [],
                "error": f"{type(result).__name__}: {result}",
            }
        else:
            detail = result
        details.append(detail)
        normalized_results.append(format_wiki_search_detail(detail))
    return normalized_results, details
