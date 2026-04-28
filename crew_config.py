"""
Crew Config — Assembles agents and tasks into executable crews.
This is the core orchestration layer.
"""
import time
import uuid
from crewai import Crew, Process

from agents.manager import create_manager_agent
from agents.strategy import create_strategy_agent
from agents.research import create_research_agent
from agents.finance import create_finance_agent
from agents.marketing import create_marketing_agent
from agents.legal import create_legal_agent
from agents.operations import create_operations_agent
from agents.product import create_product_agent
from tasks.task_templates import (
    market_research_task,
    strategy_analysis_task,
    financial_analysis_task,
    synthesis_task,
    marketing_task,
    legal_task,
    operations_task,
    product_task,
    custom_task,
)
from memory.chroma_store import get_memory_store
from memory.task_logger import get_task_logger


# ── Agent Registry ──────────────────────────────────────────────
AGENT_REGISTRY = {
    # Core agents
    "manager":    create_manager_agent,
    "strategy":   create_strategy_agent,
    "research":   create_research_agent,
    "finance":    create_finance_agent,
    # New specialist agents
    "marketing":  create_marketing_agent,
    "legal":      create_legal_agent,
    "operations": create_operations_agent,
    "product":    create_product_agent,
}

# Task template map — used by custom pipeline builder
_TASK_TEMPLATE_MAP = {
    "research":   market_research_task,
    "strategy":   strategy_analysis_task,
    "finance":    financial_analysis_task,
    "marketing":  marketing_task,
    "legal":      legal_task,
    "operations": operations_task,
    "product":    product_task,
    # manager uses synthesis as its task in pipelines
    "manager":    synthesis_task,
}


def _create_agents(agent_names: list[str], llm: str = None) -> dict:
    """Instantiate requested agents."""
    agents = {}
    for name in agent_names:
        if name not in AGENT_REGISTRY:
            raise ValueError(
                f"Unknown agent: '{name}'. Available: {list(AGENT_REGISTRY.keys())}"
            )
        agents[name] = AGENT_REGISTRY[name](llm=llm)
    return agents


# ── Crew Builders ───────────────────────────────────────────────

def build_single_agent_crew(
    task_description: str,
    agent_name: str,
    llm: str = None,
    verbose: bool = True,
) -> dict:
    """
    Build a minimal crew with exactly one named agent.
    Lets users engage research / strategy / finance / manager directly.

    Available agents: research, strategy, finance, manager
    """
    agent_name = agent_name.lower().strip()
    if agent_name not in AGENT_REGISTRY:
        raise ValueError(
            f"Unknown agent '{agent_name}'. "
            f"Available: {list(AGENT_REGISTRY.keys())}"
        )

    agent = AGENT_REGISTRY[agent_name](llm=llm)
    t = custom_task(agent, task_description)

    crew = Crew(
        agents=[agent],
        tasks=[t],
        process=Process.sequential,
        memory=False,
        verbose=verbose,
    )

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    return {
        "crew": crew,
        "task_id": task_id,
        "agents": {agent_name: agent},
        "tasks": [t],
        "objective": task_description,
    }


def build_gtm_crew(
    objective: str,
    llm: str = None,
    verbose: bool = True,
) -> dict:
    """
    GTM pipeline: Research → Marketing → Product → Manager (synthesis)
    Best for: launch strategy, new market entry, brand/product positioning.
    """
    agents = _create_agents(["manager", "research", "marketing", "product"], llm=llm)

    t_research  = market_research_task(agents["research"], objective)
    t_marketing = marketing_task(agents["marketing"], objective, context_tasks=[t_research])
    t_product   = product_task(agents["product"], objective, context_tasks=[t_research, t_marketing])
    t_synthesis = synthesis_task(agents["manager"], objective,
                                 context_tasks=[t_research, t_marketing, t_product])

    crew = Crew(
        agents=list(agents.values()),
        tasks=[t_research, t_marketing, t_product, t_synthesis],
        process=Process.sequential,
        memory=False,
        verbose=verbose,
    )

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    return {
        "crew": crew,
        "task_id": task_id,
        "agents": agents,
        "tasks": [t_research, t_marketing, t_product, t_synthesis],
        "objective": objective,
    }


def build_full_crew(
    objective: str,
    llm: str = None,
    verbose: bool = True,
) -> dict:
    """
    Full 8-agent enterprise pipeline:
    Research → Marketing → Product → Operations → Strategy → Finance → Legal → Manager

    Auto-upgrades to qwen2.5:7b for better quality on long chains.
    """
    import os
    # Auto-upgrade model for full pipeline depth
    full_llm = llm or f"ollama/{os.getenv('REASONING_MODEL', 'qwen2.5:7b')}"

    agents = _create_agents(
        ["manager", "research", "marketing", "product",
         "operations", "strategy", "finance", "legal"],
        llm=full_llm,
    )

    t_research   = market_research_task(agents["research"], objective)
    t_marketing  = marketing_task(agents["marketing"], objective,
                                  context_tasks=[t_research])
    t_product    = product_task(agents["product"], objective,
                                context_tasks=[t_research, t_marketing])
    t_operations = operations_task(agents["operations"], objective,
                                   context_tasks=[t_research, t_product])
    t_strategy   = strategy_analysis_task(agents["strategy"], objective,
                                          context_tasks=[t_research, t_marketing,
                                                         t_product, t_operations])
    t_finance    = financial_analysis_task(agents["finance"], objective,
                                           context_tasks=[t_research, t_strategy])
    t_legal      = legal_task(agents["legal"], objective,
                              context_tasks=[t_research, t_strategy, t_finance])
    t_synthesis  = synthesis_task(agents["manager"], objective,
                                  context_tasks=[t_research, t_marketing, t_product,
                                                 t_operations, t_strategy, t_finance, t_legal])

    crew = Crew(
        agents=list(agents.values()),
        tasks=[t_research, t_marketing, t_product, t_operations,
               t_strategy, t_finance, t_legal, t_synthesis],
        process=Process.sequential,
        memory=False,
        verbose=verbose,
    )

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    return {
        "crew": crew,
        "task_id": task_id,
        "agents": agents,
        "tasks": [t_research, t_marketing, t_product, t_operations,
                  t_strategy, t_finance, t_legal, t_synthesis],
        "objective": objective,
    }


def build_custom_pipeline(
    objective: str,
    agent_names: list,
    llm: str = None,
    verbose: bool = True,
) -> dict:
    """
    Build a custom pipeline from any combination of agents.
    The last agent listed always acts as the synthesizer/manager.

    Example: build_custom_pipeline(obj, ["research", "legal", "finance", "manager"])
    """
    if not agent_names:
        raise ValueError("agent_names must not be empty")

    agents = _create_agents(agent_names, llm=llm)
    tasks = []
    context_so_far = []

    for i, name in enumerate(agent_names):
        agent = agents[name]
        is_last = (i == len(agent_names) - 1)

        if is_last:
            # Final agent always synthesizes
            t = synthesis_task(agent, objective, context_tasks=context_so_far)
        elif name in _TASK_TEMPLATE_MAP:
            t = _TASK_TEMPLATE_MAP[name](agent, objective,
                                         context_tasks=context_so_far)
        else:
            t = custom_task(agent, objective)

        tasks.append(t)
        context_so_far.append(t)

    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,
        memory=False,
        verbose=verbose,
    )

    task_id = f"task_{uuid.uuid4().hex[:8]}"
    return {
        "crew": crew,
        "task_id": task_id,
        "agents": agents,
        "tasks": tasks,
        "objective": objective,
    }


def build_strategy_crew(

    objective: str,
    llm: str = None,
    verbose: bool = True,
    human_approval: bool = False,
) -> dict:
    """
    Build a full strategy analysis crew.
    Pipeline: Research → Strategy → Finance → Manager (synthesis)
    Returns dict with crew, task_id, and agents.
    """
    agents = _create_agents(
        ["manager", "research", "strategy", "finance"], llm=llm
    )

    # Build task chain with context dependencies
    t_research = market_research_task(agents["research"], objective)
    t_strategy = strategy_analysis_task(
        agents["strategy"], objective, context_tasks=[t_research]
    )
    t_finance = financial_analysis_task(
        agents["finance"], objective, context_tasks=[t_research, t_strategy]
    )
    t_synthesis = synthesis_task(
        agents["manager"],
        objective,
        context_tasks=[t_research, t_strategy, t_finance],
    )

    crew = Crew(
        agents=list(agents.values()),
        tasks=[t_research, t_strategy, t_finance, t_synthesis],
        process=Process.sequential,
        memory=False,  # Crew-level memory disabled; ChromaDB store handles persistence
        verbose=verbose,
    )

    task_id = f"task_{uuid.uuid4().hex[:8]}"

    return {
        "crew": crew,
        "task_id": task_id,
        "agents": agents,
        "tasks": [t_research, t_strategy, t_finance, t_synthesis],
        "objective": objective,
    }


def build_quick_crew(
    task_description: str,
    agent_names: list[str] = None,
    llm: str = None,
    verbose: bool = True,
) -> dict:
    """
    Build a lightweight crew for a single custom task.
    Uses manager + specified agents (default: all).
    """
    agent_names = agent_names or ["manager", "research", "strategy"]
    if "manager" not in agent_names:
        agent_names.insert(0, "manager")

    agents = _create_agents(agent_names, llm=llm)

    # Single custom task assigned to first non-manager agent
    worker = [a for name, a in agents.items() if name != "manager"][0]
    t_main = custom_task(worker, task_description)

    crew = Crew(
        agents=list(agents.values()),
        tasks=[t_main],
        process=Process.sequential,
        memory=False,  # Crew-level memory disabled; ChromaDB store handles persistence
        verbose=verbose,
    )

    task_id = f"task_{uuid.uuid4().hex[:8]}"

    return {
        "crew": crew,
        "task_id": task_id,
        "agents": agents,
        "tasks": [t_main],
        "objective": task_description,
    }


# ── Execution ───────────────────────────────────────────────────

def run_crew(crew_config: dict) -> dict:
    """
    Execute a crew and handle logging, memory storage, and error handling.
    Returns dict with result, duration, task_id, and status.
    """
    logger = get_task_logger()
    memory = get_memory_store()

    task_id = crew_config["task_id"]
    objective = crew_config["objective"]
    agent_names = list(crew_config["agents"].keys())

    # Log start
    logger.log_task_start(task_id, objective, agent_names)

    start_time = time.time()

    try:
        result = crew_config["crew"].kickoff()
        duration = time.time() - start_time

        # Convert result to string
        output_text = str(result)

        # Log completion
        logger.log_task_complete(task_id, output_text, duration=duration)

        # Store in vector memory for future learning
        memory.store_task_output(
            task_description=objective,
            output=output_text,
            agents_used=agent_names,
        )

        return {
            "status": "completed",
            "task_id": task_id,
            "output": output_text,
            "duration_seconds": round(duration, 2),
            "agents_used": agent_names,
        }

    except KeyboardInterrupt:
        duration = time.time() - start_time
        logger.log_task_error(task_id, "Cancelled by user")
        return {
            "status": "cancelled",
            "task_id": task_id,
            "output": None,
            "duration_seconds": round(duration, 2),
            "error": "Cancelled by user",
        }

    except Exception as e:
        duration = time.time() - start_time
        logger.log_task_error(task_id, str(e))
        return {
            "status": "failed",
            "task_id": task_id,
            "output": None,
            "duration_seconds": round(duration, 2),
            "error": str(e),
        }
