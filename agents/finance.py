"""
Finance Agent — Finance Director
Financial modeling, projections, ROI analysis with transparent assumptions.
"""
from crewai import Agent
from tools.search import get_search_tool
from tools.calculator import get_calculator_tool
from config.loader import load_agent_config


def create_finance_agent(llm: str = None) -> Agent:
    """Create the Finance specialist agent."""
    cfg = load_agent_config("finance")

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
        tools=[get_search_tool(), get_calculator_tool()],
    )
