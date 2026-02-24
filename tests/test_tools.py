"""Tests for exa_dspy tools."""

from unittest.mock import MagicMock, patch

import pytest

from exa_dspy.tools import (
    INTEGRATION_HEADER,
    ExaContentsTool,
    ExaFindSimilarTool,
    ExaSearchTool,
    _format_results,
    _make_client,
)


class MockResult:
    def __init__(self, title="", url="", text="", summary="", highlights=None):
        self.title = title
        self.url = url
        self.text = text
        self.summary = summary
        self.highlights = highlights


class MockSearchResponse:
    def __init__(self, results):
        self.results = results


# --- _make_client ---


def test_make_client_sets_integration_header():
    with patch("exa_dspy.tools.Exa") as mock_exa_cls:
        mock_instance = MagicMock()
        mock_instance.headers = {"x-api-key": "test", "Content-Type": "application/json"}
        mock_exa_cls.return_value = mock_instance

        client = _make_client(api_key="test-key")
        assert client.headers["x-exa-integration"] == INTEGRATION_HEADER


def test_make_client_raises_without_key():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="Exa API key"):
            _make_client(api_key=None)


def test_make_client_uses_env_var():
    with patch.dict("os.environ", {"EXA_API_KEY": "env-key"}):
        with patch("exa_dspy.tools.Exa") as mock_exa_cls:
            mock_instance = MagicMock()
            mock_instance.headers = {}
            mock_exa_cls.return_value = mock_instance

            _make_client()
            mock_exa_cls.assert_called_once_with(api_key="env-key", base_url="https://api.exa.ai")


# --- _format_results ---


def test_format_results_basic():
    results = [
        MockResult(title="Page 1", url="https://example.com/1", text="Hello world"),
        MockResult(title="Page 2", url="https://example.com/2", text="Goodbye world"),
    ]
    output = _format_results(results)
    assert "Title: Page 1" in output
    assert "URL: https://example.com/1" in output
    assert "Content: Hello world" in output
    assert "---" in output
    assert "Title: Page 2" in output


def test_format_results_truncates_text():
    long_text = "x" * 2000
    results = [MockResult(title="Long", url="https://example.com", text=long_text)]
    output = _format_results(results, max_chars_per_result=100)
    assert "..." in output
    assert len(output) < 2000


def test_format_results_with_summary_and_highlights():
    results = [
        MockResult(
            title="Page",
            url="https://example.com",
            text="content",
            summary="A summary",
            highlights=["highlight 1", "highlight 2"],
        )
    ]
    output = _format_results(results)
    assert "Summary: A summary" in output
    assert "Highlights: highlight 1 | highlight 2" in output


def test_format_results_empty():
    output = _format_results([])
    assert output == ""


# --- ExaSearchTool ---


@patch("exa_dspy.tools._make_client")
def test_search_tool_call(mock_make_client):
    mock_client = MagicMock()
    mock_client.search.return_value = MockSearchResponse(
        [
            MockResult(title="Result 1", url="https://example.com", text="Some content"),
        ]
    )
    mock_make_client.return_value = mock_client

    tool = ExaSearchTool(api_key="test")
    result = tool("test query")

    mock_client.search.assert_called_once()
    call_kwargs = mock_client.search.call_args
    assert call_kwargs.args[0] == "test query"
    assert "Title: Result 1" in result
    assert "Content: Some content" in result


@patch("exa_dspy.tools._make_client")
def test_search_tool_passes_options(mock_make_client):
    mock_client = MagicMock()
    mock_client.search.return_value = MockSearchResponse([])
    mock_make_client.return_value = mock_client

    tool = ExaSearchTool(
        api_key="test",
        num_results=10,
        search_type="neural",
        include_domains=["example.com"],
        category="news",
    )
    tool("query")

    call_kwargs = mock_client.search.call_args.kwargs
    assert call_kwargs["num_results"] == 10
    assert call_kwargs["type"] == "neural"
    assert call_kwargs["include_domains"] == ["example.com"]
    assert call_kwargs["category"] == "news"


@patch("exa_dspy.tools._make_client")
def test_search_tool_properties(mock_make_client):
    mock_make_client.return_value = MagicMock()
    tool = ExaSearchTool(api_key="test")
    assert tool.name == "exa_search"
    assert "search" in tool.desc.lower()
    assert "query" in tool.args


# --- ExaContentsTool ---


@patch("exa_dspy.tools._make_client")
def test_contents_tool_call(mock_make_client):
    mock_client = MagicMock()
    mock_client.get_contents.return_value = MockSearchResponse(
        [
            MockResult(title="Page", url="https://example.com", text="Full page content here"),
        ]
    )
    mock_make_client.return_value = mock_client

    tool = ExaContentsTool(api_key="test")
    result = tool("https://example.com")

    mock_client.get_contents.assert_called_once()
    assert mock_client.get_contents.call_args.args[0] == ["https://example.com"]
    assert "Full page content here" in result


@patch("exa_dspy.tools._make_client")
def test_contents_tool_no_results(mock_make_client):
    mock_client = MagicMock()
    mock_client.get_contents.return_value = MockSearchResponse([])
    mock_make_client.return_value = mock_client

    tool = ExaContentsTool(api_key="test")
    result = tool("https://example.com/404")
    assert "No content found" in result


@patch("exa_dspy.tools._make_client")
def test_contents_tool_properties(mock_make_client):
    mock_make_client.return_value = MagicMock()
    tool = ExaContentsTool(api_key="test")
    assert tool.name == "exa_get_contents"
    assert "url" in tool.args


# --- ExaFindSimilarTool ---


@patch("exa_dspy.tools._make_client")
def test_find_similar_tool_call(mock_make_client):
    mock_client = MagicMock()
    mock_client.find_similar.return_value = MockSearchResponse(
        [
            MockResult(title="Similar 1", url="https://similar.com", text="Similar content"),
        ]
    )
    mock_make_client.return_value = mock_client

    tool = ExaFindSimilarTool(api_key="test")
    result = tool("https://example.com")

    mock_client.find_similar.assert_called_once()
    assert mock_client.find_similar.call_args.args[0] == "https://example.com"
    assert "Similar 1" in result


@patch("exa_dspy.tools._make_client")
def test_find_similar_tool_properties(mock_make_client):
    mock_make_client.return_value = MagicMock()
    tool = ExaFindSimilarTool(api_key="test")
    assert tool.name == "exa_find_similar"
    assert "url" in tool.args
