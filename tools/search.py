"""
Web Search Tool — Wraps Tavily for agent-optimized search.
Falls back to a no-op if TAVILY_API_KEY is not set.
"""
import os
from crewai.tools import BaseTool


def get_search_tool():
    """Return a Tavily search tool if API key is available, else a stub."""
    api_key = os.getenv("TAVILY_API_KEY", "")

    if api_key and api_key != "tvly-your-key-here":
        try:
            from crewai_tools import TavilySearchTool
            return TavilySearchTool()
        except ImportError:
            print("[WARN] crewai-tools not installed. Using stub search.")
            return _StubSearchTool()
    else:
        print("[WARN] TAVILY_API_KEY not set. Web search disabled.")
        return _StubSearchTool()


class _StubSearchTool(BaseTool):
    """Placeholder search tool when Tavily is unavailable."""
    name: str = "web_search"
    description: str = (
        "Search the web for current information. "
        "NOTE: Web search is currently OFFLINE. "
        "Respond using your existing knowledge and clearly state "
        "that live data was unavailable."
    )

    def _run(self, query: str) -> str:
        return (
            f"[SEARCH OFFLINE] Could not search for: '{query}'. "
            "Web search is not configured. Please set TAVILY_API_KEY "
            "in your .env file. Proceeding with existing knowledge only."
        )
