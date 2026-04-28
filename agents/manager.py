"""
Manager Agent — Chief of Staff
Orchestrates all specialist agents, decomposes tasks, validates quality.
"""
from crewai import Agent
from tools.search import get_search_tool
from config.loader import load_agent_config


def create_manager_agent(llm: str = None) -> Agent:
    """Create the Manager/Orchestrator agent."""
    cfg = load_agent_config("manager")

    return Agent(
        role=cfg["role"],
        goal=cfg["goal"],
        backstory=cfg["backstory"],
        llm=llm or "ollama/qwen2.5:3b",
        memory=False,
        verbose=True,
        allow_delegation=True,
        max_iter=cfg.get("max_iter", 15),
        # Manager doesn't use tools directly — delegates to specialists
        tools=[],
    )
