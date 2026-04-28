"""
Strategy Agent — Strategy Director
Develops actionable business strategies with frameworks and data.
"""
from crewai import Agent
from tools.search import get_search_tool
from config.loader import load_agent_config


def create_strategy_agent(llm: str = None) -> Agent:
    """Create the Strategy specialist agent."""
    cfg = load_agent_config("strategy")

    # Build backstory with performance notes if available
    backstory = cfg["backstory"]
    perf_notes = cfg.get("backstory_performance_notes", "")
    if perf_notes:
        backstory += f"\n\nPerformance notes from past tasks: {perf_notes}"

    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=backstory,
        llm=llm or "ollama/qwen2.5:3b",
        memory=False,
        verbose=True,
        allow_delegation=False,
        max_iter=cfg.get("max_iter", 10),
        tools=[get_search_tool()],
    )
