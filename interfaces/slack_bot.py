"""
Slack Bot Interface — Receive tasks and send results via Slack.
Uses Socket Mode (no public URL needed).

Modes:
  @mention  → quick mode  (Research agent only, ~30-60s)
  /task     → full mode   (all 4 agents, 5-15 min)
  /quick    → quick mode  (Research agent only, ~30-60s)
  /history  → show last 5 tasks
  /agents   → list available agents

Setup:
1. Create Slack app at https://api.slack.com/apps
2. Enable Socket Mode
3. Add Bot Token Scopes: chat:write, app_mentions:read, commands
4. Add Slash Commands: /task, /quick, /history, /agents
5. Install to workspace
6. Set SLACK_BOT_TOKEN, SLACK_APP_TOKEN in .env
"""
import os
import threading
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Helpers ──────────────────────────────────────────────────────


def _chunk_text(text: str, size: int = 3000):
    """Split text into Slack-safe chunks."""
    return [text[i:i + size] for i in range(0, len(text), size)]


def _clean_output(output: str) -> str:
    """
    Post-process agent output for Slack:
    - If the output looks like raw JSON/dict, extract readable content.
    - Otherwise return as-is.
    """
    stripped = output.strip()
    # Detect raw JSON dump (starts with { or [)
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            import json
            data = json.loads(stripped)
            # Tavily-style: list of result dicts with content_text
            if isinstance(data, list):
                parts = []
                for item in data:
                    if isinstance(item, dict):
                        text = item.get("content_text") or item.get("content") or ""
                        url = item.get("source_url") or item.get("url") or ""
                        if text:
                            parts.append(f"• {text.strip()}" + (f" (Source: {url})" if url else ""))
                return "\n".join(parts) if parts else output
            # Single dict with answer list (Tavily response wrapper)
            if isinstance(data, dict):
                if "answer" in data and isinstance(data["answer"], list):
                    return _clean_output(json.dumps(data["answer"]))
                if "content" in data:
                    return str(data["content"])
                if "content_text" in data:
                    return str(data["content_text"])
        except Exception:
            pass
    return output


def _run_quick(task_text: str, reply_fn):
    """Run quick single-agent task and reply."""
    try:
        import os
        from crew_config import build_quick_crew, run_crew

        llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"
        crew_cfg = build_quick_crew(task_text, llm=llm)
        result = run_crew(crew_cfg)

        if result["status"] == "completed":
            output = _clean_output(result["output"])
            header = (
                f"✅ *Done* — `{result['task_id']}`\n"
                f"⏱️ {result['duration_seconds']}s | "
                f"🤖 {', '.join(result['agents_used'])}\n\n"
            )
            chunks = _chunk_text(output)
            reply_fn(header + chunks[0])
            for chunk in chunks[1:]:
                reply_fn(chunk)
        else:
            reply_fn(f"❌ *Failed* — {result.get('error', 'Unknown error')[:500]}")

    except Exception as e:
        reply_fn(f"❌ System error: {str(e)[:500]}")


def _run_full(task_text: str, reply_fn):
    """Run full 4-agent strategy pipeline and reply."""
    try:
        import os
        from crew_config import build_strategy_crew, run_crew

        llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"
        crew_cfg = build_strategy_crew(task_text, llm=llm)
        result = run_crew(crew_cfg)

        if result["status"] == "completed":
            output = _clean_output(result["output"])
            header = (
                f"✅ *Strategy Analysis Complete* — `{result['task_id']}`\n"
                f"⏱️ {result['duration_seconds']}s | "
                f"🤖 {', '.join(result['agents_used'])}\n\n"
            )
            chunks = _chunk_text(output)
            reply_fn(header + chunks[0])
            for chunk in chunks[1:]:
                reply_fn(chunk)
        else:
            reply_fn(f"❌ *Task Failed* — {result.get('error', 'Unknown error')[:500]}")

    except Exception as e:
        reply_fn(f"❌ System error: {str(e)[:500]}")


def _run_gtm(task_text: str, reply_fn):
    """Run GTM pipeline: Research → Marketing → Product → Manager."""
    try:
        import os
        from crew_config import build_gtm_crew, run_crew

        llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"
        result = run_crew(build_gtm_crew(task_text, llm=llm))

        if result["status"] == "completed":
            output = _clean_output(result["output"])
            header = (
                f"🚀 *GTM Analysis Complete* — `{result['task_id']}`\n"
                f"⏱️ {result['duration_seconds']}s | "
                f"🤖 Research → Marketing → Product → Manager\n\n"
            )
            chunks = _chunk_text(output)
            reply_fn(header + chunks[0])
            for chunk in chunks[1:]:
                reply_fn(chunk)
        else:
            reply_fn(f"❌ *GTM Pipeline Failed* — {result.get('error', 'Unknown')[:500]}")

    except Exception as e:
        reply_fn(f"❌ System error: {str(e)[:500]}")


def _run_full_pipeline(task_text: str, reply_fn):
    """Run full 8-agent enterprise pipeline (uses qwen2.5:7b)."""
    try:
        from crew_config import build_full_crew, run_crew

        result = run_crew(build_full_crew(task_text))

        if result["status"] == "completed":
            output = _clean_output(result["output"])
            header = (
                f"🏛️ *Full Enterprise Analysis Complete* — `{result['task_id']}`\n"
                f"⏱️ {result['duration_seconds']}s | 8 Agents\n"
                f"🤖 Research → Marketing → Product → Ops → Strategy → Finance → Legal → Manager\n\n"
            )
            chunks = _chunk_text(output)
            reply_fn(header + chunks[0])
            for chunk in chunks[1:]:
                reply_fn(chunk)
        else:
            reply_fn(f"❌ *Full Pipeline Failed* — {result.get('error', 'Unknown')[:500]}")

    except Exception as e:
        reply_fn(f"❌ System error: {str(e)[:500]}")



def _run_single_agent(agent_name: str, task_text: str, reply_fn):
    """Run a task on a single named agent and reply."""
    try:
        import os
        from crew_config import build_single_agent_crew, run_crew

        llm = f"ollama/{os.getenv('PRIMARY_MODEL', 'qwen2.5:3b')}"
        crew_cfg = build_single_agent_crew(task_text, agent_name=agent_name, llm=llm)
        result = run_crew(crew_cfg)

        agent_emojis = {
            "research": "🔍", "strategy": "🎯",
            "finance": "💰", "manager": "🧠",
        }
        emoji = agent_emojis.get(agent_name, "🤖")

        if result["status"] == "completed":
            output = _clean_output(result["output"])
            header = (
                f"{emoji} *{agent_name.title()} Agent* — `{result['task_id']}`\n"
                f"⏱️ {result['duration_seconds']}s\n\n"
            )
            chunks = _chunk_text(output)
            reply_fn(header + chunks[0])
            for chunk in chunks[1:]:
                reply_fn(chunk)
        else:
            reply_fn(f"❌ *{agent_name.title()} Agent failed* — {result.get('error', 'Unknown')[:500]}")

    except Exception as e:
        reply_fn(f"❌ System error: {str(e)[:500]}")


# ── Bot Startup ──────────────────────────────────────────────────


def start_slack_bot():
    """Start the Slack bot in Socket Mode."""
    try:
        from slack_bolt import App
        from slack_bolt.adapter.socket_mode import SocketModeHandler
    except ImportError:
        logger.error(
            "slack-bolt not installed. Run: pip install slack-bolt slack-sdk"
        )
        return

    bot_token = os.getenv("SLACK_BOT_TOKEN")
    app_token = os.getenv("SLACK_APP_TOKEN")

    if not bot_token or bot_token.startswith("xoxb-your"):
        logger.warning("SLACK_BOT_TOKEN not configured. Slack bot disabled.")
        return

    if not app_token or app_token.startswith("xapp-your"):
        logger.warning("SLACK_APP_TOKEN not configured. Slack bot disabled.")
        return

    app = App(token=bot_token)

    # ── @mention → Quick mode ────────────────────────────────────

    @app.event("app_mention")
    def handle_mention(event, say):
        """@mention handler — detects built-in commands or runs quick mode."""
        text = event.get("text", "")
        user = event.get("user", "unknown")

        # Strip bot mention tag: <@BOTID> rest of message
        parts = text.split(">", 1)
        task_text = parts[1].strip() if len(parts) > 1 else text.strip()
        cmd = task_text.lower().lstrip("/").strip()

        # ── Built-in commands via @mention ────────────────────────
        if not task_text or cmd in ("help", ""):
            say(
                "👋 *How to use me:*\n\n"
                "⚡ *Quick answer:* `@AGENT101 What is the market size for AI?`\n\n"
                "🤖 *Direct agent access:*\n"
                "  `@AGENT101 /research` — 🔍 Research Analyst\n"
                "  `@AGENT101 /strategy` — 🎯 Strategy Director\n"
                "  `@AGENT101 /finance` — 💰 Finance Director\n"
                "  `@AGENT101 /marketing` — 🎨 CMO / Growth\n"
                "  `@AGENT101 /legal` — ⚖️ General Counsel\n"
                "  `@AGENT101 /operations` — ⚙️ COO / Operations\n"
                "  `@AGENT101 /product` — 🛠️ Chief Product Officer\n"
                "  `@AGENT101 /manager` — 🧠 Chief of Staff\n\n"
                "🚀 *Pipelines:*\n"
                "  `@AGENT101 /task <obj>` — Strategy pipeline (4 agents)\n"
                "  `@AGENT101 /gtm <obj>` — GTM pipeline (Research→Marketing→Product→Manager)\n"
                "  `@AGENT101 /full <obj>` — Full enterprise (8 agents, ~20-40 min)\n\n"
                "📋 `@AGENT101 /agents` | `@AGENT101 /history` | `@AGENT101 /help`"
            )
            return

        if cmd == "agents":
            import os
            model = os.getenv("PRIMARY_MODEL", "qwen2.5:3b")
            say(
                "*Multi-Agent System* 🟢 *Online*\n\n"
                "🧠 *Manager* — Chief of Staff\n"
                "🎯 *Strategy* — Strategy Director\n"
                "🔍 *Research* — Research Analyst\n"
                "💰 *Finance* — Finance Director\n"
                "🎨 *Marketing* — Chief Marketing Officer\n"
                "⚖️ *Legal* — General Counsel\n"
                "⚙️ *Operations* — Chief Operating Officer\n"
                "🛠️ *Product* — Chief Product Officer\n\n"
                f"🤖 Model: `ollama/{model}` | Full pipeline: `qwen2.5:7b`\n"
                "💾 Memory: ChromaDB (local)"
            )
            return

        if cmd == "history":
            from memory.task_logger import get_task_logger
            task_logger = get_task_logger()
            tasks = task_logger.get_recent_tasks(5)
            if not tasks:
                say("No tasks in history yet.")
                return
            lines = ["*Recent Tasks:*\n"]
            for t in tasks:
                emoji = {"completed": "✅", "failed": "❌", "running": "⏳"}.get(
                    t.get("status", ""), "❓"
                )
                lines.append(
                    f"{emoji} `{t.get('task_id', '')[:12]}` — "
                    f"{t.get('description', '')[:60]} "
                    f"({t.get('duration_seconds', 0):.0f}s)"
                )
            say("\n".join(lines))
            return

        # ── Pipeline shortcuts via @mention ───────────────────────
        if task_text.lower().startswith("/full"):
            objective = task_text[5:].strip()
            if not objective:
                say("Usage: `@AGENT101 /full <your objective>`")
                return
            say(
                f"🏛️ *Full 8-Agent Pipeline* — <@{user}>\n"
                f"📋 *Objective:* {objective}\n"
                f"🤖 Research → Marketing → Product → Ops → Strategy → Finance → Legal → Manager\n"
                f"⏳ ETA: 20–40 minutes | Model: `qwen2.5:7b`"
            )
            threading.Thread(target=_run_full_pipeline, args=(objective, say), daemon=True).start()
            return

        if task_text.lower().startswith("/gtm"):
            objective = task_text[4:].strip()
            if not objective:
                say("Usage: `@AGENT101 /gtm <your objective>`")
                return
            say(
                f"🚀 *GTM Pipeline* — <@{user}>\n"
                f"📋 *Objective:* {objective}\n"
                f"🤖 Research → Marketing → Product → Manager\n"
                f"⏳ ETA: 5–10 minutes..."
            )
            threading.Thread(target=_run_gtm, args=(objective, say), daemon=True).start()
            return

        # ── /task shortcut via @mention ───────────────────────────
        if task_text.lower().startswith("/task"):
            objective = task_text[5:].strip()
            if not objective:
                say("Usage: `@AGENT101 /task <your strategic objective>`")
                return
            say(
                f"🚀 *Full strategy analysis* — <@{user}>\n"
                f"📋 *Objective:* {objective}\n"
                f"🤖 Manager → Research → Strategy → Finance\n"
                f"⏳ ETA: 5–15 minutes..."
            )
            threading.Thread(target=_run_full, args=(objective, say), daemon=True).start()
            return

        # ── /quick shortcut via @mention ──────────────────────────
        if task_text.lower().startswith("/quick"):
            task_text = task_text[6:].strip()
            if not task_text:
                say("Usage: `@AGENT101 /quick <your question>`")
                return

        # ── Direct single-agent shortcuts ─────────────────────────
        AGENT_SHORTCUTS = {
            "/research":   ("research",   "🔍", "Research Analyst"),
            "/strategy":   ("strategy",   "🎯", "Strategy Director"),
            "/finance":    ("finance",    "💰", "Finance Director"),
            "/marketing":  ("marketing",  "🎨", "Marketing Director"),
            "/legal":      ("legal",      "⚖️", "General Counsel"),
            "/operations": ("operations", "⚙️", "Operations Director"),
            "/product":    ("product",    "🛠️", "Product Director"),
            "/manager":    ("manager",    "🧠", "Manager"),
        }
        for prefix, (agent_name, emoji, label) in AGENT_SHORTCUTS.items():
            if task_text.lower().startswith(prefix):
                query = task_text[len(prefix):].strip()
                if not query:
                    say(f"Usage: `@AGENT101 {prefix} <your question>`")
                    return
                say(
                    f"{emoji} *{label}* engaged — <@{user}>\n"
                    f"📋 *Query:* {query}\n"
                    f"⏳ Working on it..."
                )
                threading.Thread(
                    target=_run_single_agent,
                    args=(agent_name, query, say),
                    daemon=True,
                ).start()
                return

        # ── Default: Quick mode ───────────────────────────────────
        say(
            f"⚡ *Quick mode* — <@{user}>\n"
            f"📋 *Query:* {task_text}\n"
            f"🤖 Research Analyst on it... (~1 min)\n"
            f"_Direct agent? Try: `@AGENT101 /research {task_text[:40]}`_"
        )
        threading.Thread(target=_run_quick, args=(task_text, say), daemon=True).start()



    # ── /quick → Quick mode ──────────────────────────────────────

    @app.command("/quick")
    def handle_quick_command(ack, respond, command):
        """Fast single-agent answer."""
        ack()
        task_text = command.get("text", "").strip()

        if not task_text:
            respond("Usage: `/quick <your question>`")
            return

        respond(
            f"⚡ *Quick mode* — processing...\n"
            f"📋 *Query:* {task_text}\n"
            f"⏳ Research Analyst working (~1 min)..."
        )

        threading.Thread(
            target=_run_quick, args=(task_text, respond), daemon=True
        ).start()

    # ── /task → Full 4-agent pipeline ───────────────────────────

    @app.command("/task")
    def handle_task_command(ack, respond, command):
        """Full strategy analysis via all 4 agents."""
        ack()
        task_text = command.get("text", "").strip()

        if not task_text:
            respond("Usage: `/task <strategic objective>`")
            return

        respond(
            f"🚀 *Full strategy analysis started*\n"
            f"📋 *Objective:* {task_text}\n"
            f"🤖 Assigning: Manager → Research → Strategy → Finance\n"
            f"⏳ ETA: 5–15 minutes depending on complexity..."
        )

        threading.Thread(
            target=_run_full, args=(task_text, respond), daemon=True
        ).start()

    # ── /history ─────────────────────────────────────────────────

    @app.command("/history")
    def handle_history_command(ack, respond, command):
        """Show recent task history."""
        ack()
        from memory.task_logger import get_task_logger

        task_logger = get_task_logger()
        tasks = task_logger.get_recent_tasks(5)

        if not tasks:
            respond("No tasks in history yet.")
            return

        lines = ["*Recent Tasks:*\n"]
        for t in tasks:
            emoji = {"completed": "✅", "failed": "❌", "running": "⏳"}.get(
                t.get("status", ""), "❓"
            )
            lines.append(
                f"{emoji} `{t.get('task_id', '')[:12]}` — "
                f"{t.get('description', '')[:60]} "
                f"({t.get('duration_seconds', 0):.0f}s)"
            )

        respond("\n".join(lines))

    # ── /agents ──────────────────────────────────────────────────

    @app.command("/agents")
    def handle_agents_command(ack, respond, command):
        """List available agents."""
        ack()
        import os
        model = os.getenv("PRIMARY_MODEL", "qwen2.5:3b")
        respond(
            f"*Multi-Agent System Status* 🟢\n"
            f"🧠 *Manager* — Chief of Staff (orchestrator)\n"
            f"🎯 *Strategy* — Strategy Director\n"
            f"🔍 *Research* — Research Analyst\n"
            f"💰 *Finance* — Finance Director\n\n"
            f"🤖 Model: `ollama/{model}` (local)\n"
            f"💾 Memory: ChromaDB (local)\n"
        )

    # ── Start ─────────────────────────────────────────────────────

    logger.info("Starting Slack bot in Socket Mode...")
    handler = SocketModeHandler(app, app_token)
    handler.start()


def start_slack_bot_background():
    """Start Slack bot in a background thread."""
    thread = threading.Thread(target=start_slack_bot, daemon=True)
    thread.start()
    return thread
