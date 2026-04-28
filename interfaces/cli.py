"""
CLI Interface — Rich terminal UI for the multi-agent system.
"""
import sys
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.markdown import Markdown

from memory.task_logger import get_task_logger
from memory.chroma_store import get_memory_store

console = Console()


def print_banner():
    """Show startup banner."""
    console.print(
        Panel.fit(
            "[bold cyan]Multi-Agent Operations System[/bold cyan]\n"
            "[dim]Strategy • Research • Finance • Manager[/dim]\n"
            "[dim]Local-first • Memory-enabled • Self-improving[/dim]",
            border_style="cyan",
        )
    )


def print_result(result: dict):
    """Pretty-print a task result."""
    status_color = {
        "completed": "green",
        "failed": "red",
        "cancelled": "yellow",
    }.get(result["status"], "white")

    console.print()
    console.print(
        Panel(
            f"[bold {status_color}]Status: {result['status'].upper()}[/]\n"
            f"Task ID: {result['task_id']}\n"
            f"Duration: {result['duration_seconds']}s\n"
            f"Agents: {', '.join(result.get('agents_used', []))}",
            title="[bold]Task Result[/bold]",
            border_style=status_color,
        )
    )

    if result.get("output"):
        console.print()
        console.print(Panel(
            Markdown(result["output"]),
            title="[bold]Output[/bold]",
            border_style="blue",
            padding=(1, 2),
        ))

    if result.get("error"):
        console.print(f"\n[red]Error: {result['error']}[/red]")


def show_history():
    """Show recent task history."""
    logger = get_task_logger()
    tasks = logger.get_recent_tasks(10)

    if not tasks:
        console.print("[dim]No tasks in history yet.[/dim]")
        return

    table = Table(title="Recent Tasks", border_style="cyan")
    table.add_column("ID", style="dim")
    table.add_column("Description", max_width=50)
    table.add_column("Status")
    table.add_column("Score")
    table.add_column("Duration")
    table.add_column("Date", style="dim")

    for t in tasks:
        status_style = {
            "completed": "green",
            "failed": "red",
            "running": "yellow",
        }.get(t.get("status", ""), "white")

        table.add_row(
            t.get("task_id", "")[:12],
            (t.get("description", "")[:50] + "..."
             if len(t.get("description", "")) > 50
             else t.get("description", "")),
            f"[{status_style}]{t.get('status', 'unknown')}[/]",
            str(t.get("quality_score", "-")),
            f"{t.get('duration_seconds', 0):.1f}s" if t.get("duration_seconds") else "-",
            t.get("created_at", "")[:16],
        )

    console.print(table)


def show_memory_stats():
    """Show memory store statistics."""
    memory = get_memory_store()
    stats = memory.stats()

    if not stats:
        console.print("[dim]Memory store is empty.[/dim]")
        return

    table = Table(title="Memory Store", border_style="cyan")
    table.add_column("Namespace")
    table.add_column("Documents", justify="right")

    for name, count in stats.items():
        table.add_row(name, str(count))

    console.print(table)


def show_agent_stats():
    """Show per-agent performance metrics."""
    logger = get_task_logger()
    stats = logger.get_agent_stats()

    if not stats:
        console.print("[dim]No agent metrics yet.[/dim]")
        return

    table = Table(title="Agent Performance", border_style="cyan")
    table.add_column("Agent")
    table.add_column("Actions", justify="right")
    table.add_column("Success Rate", justify="right")
    table.add_column("Avg Duration", justify="right")

    for s in stats:
        success_rate = (
            f"{(s['successes'] / s['total_actions'] * 100):.0f}%"
            if s["total_actions"] > 0 else "-"
        )
        table.add_row(
            s["agent_name"],
            str(s["total_actions"]),
            success_rate,
            f"{s['avg_duration']:.1f}s" if s["avg_duration"] else "-",
        )

    console.print(table)


def interactive_mode():
    """Run interactive REPL mode."""
    print_banner()
    console.print("\n[cyan]Commands:[/cyan]")
    console.print("  [bold]task[/bold] <description>  — Run a strategy analysis")
    console.print("  [bold]quick[/bold] <question>    — Quick single-agent task")
    console.print("  [bold]history[/bold]             — Show task history")
    console.print("  [bold]memory[/bold]              — Show memory stats")
    console.print("  [bold]agents[/bold]              — Show agent performance")
    console.print("  [bold]quit[/bold]                — Exit")
    console.print()

    while True:
        try:
            user_input = Prompt.ask("[bold cyan]>>>[/bold cyan]").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q"):
                console.print("[dim]Shutting down.[/dim]")
                break

            if user_input.lower() == "history":
                show_history()
                continue

            if user_input.lower() == "memory":
                show_memory_stats()
                continue

            if user_input.lower() == "agents":
                show_agent_stats()
                continue

            # Task execution
            if user_input.lower().startswith("quick "):
                description = user_input[6:].strip()
                return ("quick", description)

            if user_input.lower().startswith("task "):
                description = user_input[5:].strip()
                return ("strategy", description)

            # Default: treat as strategy task
            return ("strategy", user_input)

        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Interrupted.[/dim]")
            break

    return None
