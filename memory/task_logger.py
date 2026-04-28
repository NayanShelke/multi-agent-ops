"""
Task Logger — SQLite-backed structured task history.
Logs every task execution for debugging, metrics, and improvement.
"""
import os
import json
import sqlite3
from datetime import datetime


_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "task_history.db",
)


class TaskLogger:
    """SQLite-backed task execution logger."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or _DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT UNIQUE NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT DEFAULT 'medium',
                    agents_used TEXT,
                    status TEXT DEFAULT 'pending',
                    output TEXT,
                    quality_score INTEGER DEFAULT 0,
                    error TEXT,
                    duration_seconds REAL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    metadata TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_name TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    action TEXT,
                    duration_seconds REAL,
                    tokens_used INTEGER DEFAULT 0,
                    success INTEGER DEFAULT 1,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (task_id) REFERENCES tasks(task_id)
                )
            """)
            conn.commit()

    def log_task_start(
        self,
        task_id: str,
        description: str,
        agents: list[str],
        priority: str = "medium",
    ) -> str:
        """Log the start of a task."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO tasks
                   (task_id, description, priority, agents_used, status, created_at)
                   VALUES (?, ?, ?, ?, 'running', ?)""",
                (
                    task_id,
                    description,
                    priority,
                    json.dumps(agents),
                    datetime.now().isoformat(),
                ),
            )
            conn.commit()
        return task_id

    def log_task_complete(
        self,
        task_id: str,
        output: str,
        quality_score: int = 0,
        duration: float = 0,
    ):
        """Log task completion."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """UPDATE tasks
                   SET status='completed', output=?, quality_score=?,
                       duration_seconds=?, completed_at=?
                   WHERE task_id=?""",
                (
                    output[:10000],  # Truncate very long outputs
                    quality_score,
                    duration,
                    datetime.now().isoformat(),
                    task_id,
                ),
            )
            conn.commit()

    def log_task_error(self, task_id: str, error: str):
        """Log task failure."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """UPDATE tasks
                   SET status='failed', error=?, completed_at=?
                   WHERE task_id=?""",
                (str(error)[:5000], datetime.now().isoformat(), task_id),
            )
            conn.commit()

    def log_agent_action(
        self,
        agent_name: str,
        task_id: str,
        action: str,
        duration: float = 0,
        tokens: int = 0,
        success: bool = True,
    ):
        """Log an individual agent action within a task."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO agent_metrics
                   (agent_name, task_id, action, duration_seconds,
                    tokens_used, success, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    agent_name,
                    task_id,
                    action,
                    duration,
                    tokens,
                    1 if success else 0,
                    datetime.now().isoformat(),
                ),
            )
            conn.commit()

    def get_recent_tasks(self, limit: int = 10) -> list[dict]:
        """Get recent task history."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT task_id, description, status, quality_score,
                          duration_seconds, created_at, completed_at
                   FROM tasks
                   ORDER BY created_at DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_agent_stats(self) -> list[dict]:
        """Get per-agent performance stats."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT agent_name,
                       COUNT(*) as total_actions,
                       SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) as successes,
                       AVG(duration_seconds) as avg_duration,
                       SUM(tokens_used) as total_tokens
                FROM agent_metrics
                GROUP BY agent_name
            """).fetchall()
            return [dict(r) for r in rows]

    def get_task_detail(self, task_id: str) -> dict | None:
        """Get full details for a specific task."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            return dict(row) if row else None


# Module-level singleton
_logger = None


def get_task_logger() -> TaskLogger:
    """Get the global task logger singleton."""
    global _logger
    if _logger is None:
        _logger = TaskLogger()
    return _logger
