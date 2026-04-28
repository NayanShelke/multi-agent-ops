"""
Multi-Agent Operations System — Main Entry Point
Usage:
    python main.py                                  # Interactive mode
    python main.py --task "Your task description"   # Direct task
    python main.py --quick "Quick question"         # Single-agent quick task
    python main.py --slack                          # Start Slack bot
    python main.py --history                        # Show task history
    python main.py --stats                          # Show system stats
"""
import os
import sys
import argparse
import logging

# Enforce UTF-8 for Windows console (fixes emoji encoding errors)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def ensure_dirs():
    """Create necessary directories."""
    base = os.path.dirname(os.path.abspath(__file__))
    for d in ["logs", "data", "outputs/reports"]:
        os.makedirs(os.path.join(base, d), exist_ok=True)

# Create dirs before setting up logging to file
ensure_dirs()

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "logs",
                "system.log",
            ),
            encoding="utf-8",
        ),
    ],
)

logger = logging.getLogger("main")


def run_single_agent(agent_name: str, description: str, verbose: bool = True):
    """Execute a task using a single named agent."""
    from interfaces.cli import console, print_result
    from crew_config import build_single_agent_crew, run_crew
    import os

    llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"

    agent_emojis = {
        "research": "🔍",
        "strategy": "🎯",
        "finance": "💰",
        "manager": "🧠",
    }
    emoji = agent_emojis.get(agent_name.lower(), "🤖")

    console.print(f"\n[bold cyan]{emoji} Engaging {agent_name.title()} Agent directly...[/bold cyan]")
    console.print(f"[dim]Model: {llm}[/dim]\n")

    crew_cfg = build_single_agent_crew(
        task_description=description,
        agent_name=agent_name,
        llm=llm,
        verbose=verbose,
    )
    result = run_crew(crew_cfg)
    print_result(result)
    return result


def run_task(description: str, mode: str = "strategy", verbose: bool = True):
    """Execute a task through the agent system."""
    from interfaces.cli import console, print_result
    from crew_config import build_strategy_crew, build_quick_crew, run_crew
    from rich.progress import Progress, SpinnerColumn, TextColumn

    llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"

    console.print(f"\n[bold cyan]🚀 Starting task...[/bold cyan]")
    console.print(f"[dim]Model: {llm}[/dim]")
    console.print(f"[dim]Mode: {mode}[/dim]\n")

    # Build crew
    if mode == "strategy":
        crew_cfg = build_strategy_crew(description, llm=llm, verbose=verbose)
        console.print(
            f"[cyan]Agents: Manager → Research → Strategy → Finance[/cyan]\n"
        )
    else:
        crew_cfg = build_quick_crew(description, llm=llm, verbose=verbose)
        console.print(
            f"[cyan]Agents: {', '.join(crew_cfg['agents'].keys())}[/cyan]\n"
        )

    # Execute
    result = run_crew(crew_cfg)
    print_result(result)

    # Save report to file
    if result["status"] == "completed" and result.get("output"):
        report_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "outputs",
            "reports",
            f"{result['task_id']}.md",
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"# Task: {description}\n\n")
            f.write(f"Task ID: {result['task_id']}\n")
            f.write(f"Duration: {result['duration_seconds']}s\n")
            f.write(f"Agents: {', '.join(result['agents_used'])}\n\n---\n\n")
            f.write(result["output"])

        console.print(f"\n[dim]📄 Report saved: {report_path}[/dim]")

    return result


def main():
    """Main entry point."""
    ensure_dirs()

    parser = argparse.ArgumentParser(
        description="Multi-Agent Operations System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--task", "-t",
        type=str,
        help="Run a full strategy analysis task",
    )
    parser.add_argument(
        "--quick", "-q",
        type=str,
        help="Run a quick single-agent task",
    )
    parser.add_argument(
        "--slack",
        action="store_true",
        help="Start the Slack bot",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Show recent task history",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show system statistics",
    )
    parser.add_argument(
        "--agent", "-a",
        type=str,
        metavar="AGENT",
        help=(
            "Engage a single agent directly. "
            "Options: research | strategy | finance | manager | "
            "marketing | legal | operations | product"
        ),
    )
    parser.add_argument(
        "--agent-task",
        type=str,
        metavar="TASK",
        help="Task description for --agent (required when using --agent)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=True,
        help="Show verbose agent output (default: True)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose agent output",
    )
    parser.add_argument(
        "--gtm",
        type=str,
        metavar="OBJECTIVE",
        help="GTM pipeline: Research → Marketing → Product → Manager",
    )
    parser.add_argument(
        "--full",
        type=str,
        metavar="OBJECTIVE",
        help="Full 8-agent pipeline (auto-uses qwen2.5:7b): Research → Marketing → Product → Operations → Strategy → Finance → Legal → Manager",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        metavar="AGENTS",
        help="Custom pipeline: comma-separated agent names, e.g. research,legal,finance,manager",
    )
    parser.add_argument(
        "--pipeline-task",
        type=str,
        metavar="OBJECTIVE",
        help="Objective for --pipeline (required when using --pipeline)",
    )

    args = parser.parse_args()

    from interfaces.cli import (
        print_banner,
        show_history,
        show_memory_stats,
        show_agent_stats,
        interactive_mode,
        console,
    )

    # ── Direct commands ─────────────────────────────────────────
    if args.history:
        show_history()
        return

    if args.stats:
        show_memory_stats()
        show_agent_stats()
        return

    if args.slack:
        print_banner()
        console.print("[cyan]Starting Slack bot...[/cyan]")
        from interfaces.slack_bot import start_slack_bot
        start_slack_bot()
        return

    if args.agent:
        print_banner()
        task_desc = args.agent_task
        if not task_desc:
            console.print(
                "[red]Error: --agent requires --agent-task\n"
                "Example: python main.py --agent research --agent-task \"What is the ISRO budget?\"[/red]"
            )
            return
        run_single_agent(args.agent, task_desc, verbose=not args.quiet)
        return

    if args.task:
        print_banner()
        run_task(args.task, mode="strategy", verbose=not args.quiet)
        return

    if args.quick:
        print_banner()
        run_task(args.quick, mode="quick", verbose=not args.quiet)
        return

    if args.gtm:
        print_banner()
        from crew_config import build_gtm_crew, run_crew
        console.print("[bold cyan]🚀 GTM Pipeline: Research → Marketing → Product → Manager[/bold cyan]\n")
        llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"
        crew_cfg = build_gtm_crew(args.gtm, llm=llm, verbose=not args.quiet)
        from interfaces.cli import print_result
        result = run_crew(crew_cfg)
        print_result(result)
        return

    if args.full:
        print_banner()
        from crew_config import build_full_crew, run_crew
        console.print("[bold cyan]🏛️ Full 8-Agent Pipeline (qwen2.5:7b) — Research → Marketing → Product → Ops → Strategy → Finance → Legal → Manager[/bold cyan]\n")
        result = run_crew(build_full_crew(args.full, verbose=not args.quiet))
        from interfaces.cli import print_result
        print_result(result)
        return

    if args.pipeline:
        print_banner()
        objective = args.pipeline_task
        if not objective:
            console.print(
                "[red]Error: --pipeline requires --pipeline-task\n"
                "Example: python main.py --pipeline research,legal,finance,manager "
                "--pipeline-task \"FinTech expansion into EU\"[/red]"
            )
            return
        from crew_config import build_custom_pipeline, run_crew
        agent_list = [a.strip() for a in args.pipeline.split(",")]
        console.print(f"[bold cyan]🔀 Custom Pipeline: {' → '.join(agent_list)}[/bold cyan]\n")
        llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"
        result = run_crew(build_custom_pipeline(objective, agent_list, llm=llm, verbose=not args.quiet))
        from interfaces.cli import print_result
        print_result(result)
        return

    # ── Interactive mode ────────────────────────────────────────
    result = interactive_mode()
    if result:
        mode, description = result
        run_task(description, mode=mode, verbose=not args.quiet)


if __name__ == "__main__":
    main()
