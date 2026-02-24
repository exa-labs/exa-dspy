"""Exa tools for DSPy ReAct agents.

Each tool class wraps the Exa API and produces callable functions
that can be passed directly to dspy.ReAct's `tools` parameter.
"""

from __future__ import annotations

import os
from typing import Optional

from exa_py import Exa

INTEGRATION_HEADER = "exa-dspy"


def _make_client(api_key: Optional[str] = None, base_url: str = "https://api.exa.ai") -> Exa:
    key = api_key or os.environ.get("EXA_API_KEY")
    if not key:
        raise ValueError("Exa API key must be provided or set in EXA_API_KEY environment variable")
    client = Exa(api_key=key, base_url=base_url)
    client.headers["x-exa-integration"] = INTEGRATION_HEADER
    return client


def _format_results(results: list, max_chars_per_result: int = 1000) -> str:
    """Format Exa search results into a string suitable for LLM consumption."""
    parts = []
    for r in results:
        title = getattr(r, "title", None) or ""
        url = getattr(r, "url", None) or ""
        text = getattr(r, "text", None) or ""
        if text and len(text) > max_chars_per_result:
            text = text[:max_chars_per_result] + "..."
        summary = getattr(r, "summary", None) or ""
        highlights = getattr(r, "highlights", None)

        entry = f"Title: {title}\nURL: {url}"
        if summary:
            entry += f"\nSummary: {summary}"
        if text:
            entry += f"\nContent: {text}"
        if highlights:
            entry += f"\nHighlights: {' | '.join(highlights)}"
        parts.append(entry)
    return "\n\n---\n\n".join(parts)


class ExaSearchTool:
    """Web search tool for DSPy ReAct agents using Exa's search API.

    Wraps exa.search() and returns formatted text results that ReAct agents
    can reason over. Supports neural, keyword, and auto search modes, domain
    filtering, date filtering, and content retrieval options.

    Usage with dspy.ReAct:
        tool = ExaSearchTool(num_results=5)
        agent = dspy.ReAct("question -> answer", tools=[tool])

    Usage as standalone function:
        tool = ExaSearchTool()
        results = tool("latest developments in quantum computing")
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.exa.ai",
        num_results: int = 5,
        search_type: str = "auto",
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
        category: Optional[str] = None,
        livecrawl: Optional[str] = None,
        summary: bool = False,
        highlights: bool = False,
        max_chars_per_result: int = 1000,
    ):
        self._client = _make_client(api_key, base_url)
        self._num_results = num_results
        self._search_type = search_type
        self._include_domains = include_domains
        self._exclude_domains = exclude_domains
        self._start_published_date = start_published_date
        self._end_published_date = end_published_date
        self._category = category
        self._livecrawl = livecrawl
        self._summary = summary
        self._highlights = highlights
        self._max_chars_per_result = max_chars_per_result

    @property
    def name(self) -> str:
        return "exa_search"

    @property
    def desc(self) -> str:
        return "Search the web using Exa. Returns titles, URLs, and content for the most relevant pages."

    @property
    def args(self) -> dict:
        return {
            "query": {
                "type": "string",
                "description": "The search query. Can be a natural language question or keyword query.",
            }
        }

    def __call__(self, query: str) -> str:
        """Search the web using Exa and return formatted results."""
        contents: dict = {"text": {"max_characters": self._max_chars_per_result}}
        if self._summary:
            contents["summary"] = True
        if self._highlights:
            contents["highlights"] = True
        if self._livecrawl:
            contents["livecrawl"] = self._livecrawl

        kwargs: dict = {
            "num_results": self._num_results,
            "type": self._search_type,
            "contents": contents,
        }
        if self._include_domains:
            kwargs["include_domains"] = self._include_domains
        if self._exclude_domains:
            kwargs["exclude_domains"] = self._exclude_domains
        if self._start_published_date:
            kwargs["start_published_date"] = self._start_published_date
        if self._end_published_date:
            kwargs["end_published_date"] = self._end_published_date
        if self._category:
            kwargs["category"] = self._category

        response = self._client.search(query, **kwargs)
        return _format_results(response.results, self._max_chars_per_result)


class ExaContentsTool:
    """Content fetching tool for DSPy ReAct agents using Exa's contents API.

    Wraps exa.get_contents() and returns extracted page text. Useful when
    a ReAct agent has a URL and needs to read the page content.

    Usage with dspy.ReAct:
        search_tool = ExaSearchTool()
        contents_tool = ExaContentsTool()
        agent = dspy.ReAct("question -> answer", tools=[search_tool, contents_tool])
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.exa.ai",
        max_characters: int = 5000,
        summary: bool = False,
        highlights: bool = False,
        livecrawl: Optional[str] = None,
    ):
        self._client = _make_client(api_key, base_url)
        self._max_characters = max_characters
        self._summary = summary
        self._highlights = highlights
        self._livecrawl = livecrawl

    @property
    def name(self) -> str:
        return "exa_get_contents"

    @property
    def desc(self) -> str:
        return "Fetch and extract clean text content from a URL using Exa."

    @property
    def args(self) -> dict:
        return {
            "url": {
                "type": "string",
                "description": "The URL to fetch content from.",
            }
        }

    def __call__(self, url: str) -> str:
        """Fetch content from a URL using Exa's contents API."""
        kwargs: dict = {
            "text": {"max_characters": self._max_characters},
        }
        if self._summary:
            kwargs["summary"] = True
        if self._highlights:
            kwargs["highlights"] = True
        if self._livecrawl:
            kwargs["livecrawl"] = self._livecrawl

        response = self._client.get_contents([url], **kwargs)
        if not response.results:
            return f"No content found for URL: {url}"
        return _format_results(response.results, self._max_characters)


class ExaFindSimilarTool:
    """Find similar pages tool for DSPy ReAct agents using Exa's find_similar API.

    Given a URL, finds other pages with similar content. Useful for research
    agents that need to explore related sources.

    Usage with dspy.ReAct:
        tool = ExaFindSimilarTool()
        agent = dspy.ReAct("question -> answer", tools=[tool])
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.exa.ai",
        num_results: int = 5,
        include_domains: Optional[list[str]] = None,
        exclude_domains: Optional[list[str]] = None,
        exclude_source_domain: bool = False,
        max_chars_per_result: int = 1000,
    ):
        self._client = _make_client(api_key, base_url)
        self._num_results = num_results
        self._include_domains = include_domains
        self._exclude_domains = exclude_domains
        self._exclude_source_domain = exclude_source_domain
        self._max_chars_per_result = max_chars_per_result

    @property
    def name(self) -> str:
        return "exa_find_similar"

    @property
    def desc(self) -> str:
        return "Find web pages similar to a given URL using Exa."

    @property
    def args(self) -> dict:
        return {
            "url": {
                "type": "string",
                "description": "The URL to find similar pages for.",
            }
        }

    def __call__(self, url: str) -> str:
        """Find similar pages to a given URL."""
        kwargs: dict = {
            "num_results": self._num_results,
            "contents": {"text": {"max_characters": self._max_chars_per_result}},
        }
        if self._include_domains:
            kwargs["include_domains"] = self._include_domains
        if self._exclude_domains:
            kwargs["exclude_domains"] = self._exclude_domains
        if self._exclude_source_domain:
            kwargs["exclude_source_domain"] = True

        response = self._client.find_similar(url, **kwargs)
        return _format_results(response.results, self._max_chars_per_result)
