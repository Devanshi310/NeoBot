"""
utils/search_utils.py
Performs real-time web searches using the Tavily API.
Falls back gracefully if the API key is missing or the search fails.
"""

from config.config import TAVILY_API_KEY


def web_search(query: str, max_results: int = 3) -> str:
    """
    Search the web for up-to-date legal information using Tavily.

    Parameters
    ----------
    query       : the search query string
    max_results : number of results to return

    Returns
    -------
    str – formatted search results, or empty string on failure
    """
    if not TAVILY_API_KEY:
        return ""   # silently skip if key not configured

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=TAVILY_API_KEY)
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
            include_answer=True,
        )

        results = []

        # Tavily sometimes returns a direct answer
        if response.get("answer"):
            results.append(f"**Summary:** {response['answer']}")

        # Individual search result snippets
        for item in response.get("results", []):
            title   = item.get("title", "No title")
            url     = item.get("url", "")
            content = item.get("content", "")[:400]   # trim long snippets
            results.append(f"**{title}**\n{content}\nSource: {url}")

        return "\n\n".join(results) if results else ""

    except ImportError:
        return ""   # tavily not installed
    except Exception as e:
        # Log but don't crash the app
        print(f"[search_utils] Web search error: {e}")
        return ""


def should_search_web(query: str, has_document: bool) -> bool:
    """
    Heuristic: decide whether a web search would add value.

    Triggers web search when:
    - No document is uploaded, OR
    - The query contains keywords suggesting need for current/external info
    """
    web_keywords = [
        "latest", "recent", "current", "2024", "2025", "law", "act",
        "regulation", "statute", "amendment", "case", "judgment", "ruling",
        "penalty", "fine", "compliance", "gdpr", "hipaa",
    ]
    query_lower = query.lower()
    keyword_match = any(kw in query_lower for kw in web_keywords)
    return (not has_document) or keyword_match
