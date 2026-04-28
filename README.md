# Local-First Multi-Agent Operations System

A robust, local-first multi-agent system powered by **CrewAI**, **Ollama** (Qwen 2.5), and **ChromaDB**. It orchestrates a team of 8 specialized AI agents that can work independently or together in a fully automated pipeline to execute complex business tasks, ranging from strategy and research to legal and operations analysis.

It includes a built-in Slack bot for easy interaction and a CLI for terminal execution.

## 🤖 The Agents
1. 🧠 **Manager** (Chief of Staff): Orchestrates and synthesizes final reports.
2. 🔍 **Research**: Gathers and verifies factual data.
3. 🎯 **Strategy**: Market analysis and competitive positioning.
4. 💰 **Finance**: ROI, financial modeling, and cost analysis.
5. 🎨 **Marketing**: Go-to-market strategy and audience segmentation.
6. ⚖️ **Legal**: Compliance and risk assessment.
7. ⚙️ **Operations**: Process optimization and supply chain.
8. 🛠️ **Product**: Feature prioritization (RICE) and roadmapping.

## 🚀 Key Features
*   **Fully Local:** Runs entirely on your machine using Ollama (no API costs, complete privacy).
*   **Slack Bot Integration:** Interact with agents individually or trigger full pipelines directly from Slack via `@mentions`.
*   **Persistent Memory:** Uses ChromaDB and SQLite to maintain task history and memory across sessions.
*   **Dynamic Pipelines:** Run quick single-agent queries, a 4-agent Go-To-Market pipeline, or a deep 8-agent enterprise analysis.
*   **Structured Outputs:** Enforces clear, plain-English prose without raw JSON dumps.

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd multi-agent-ops
   ```

2. **Set up virtual environment:**
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   Rename `.env.example` to `.env` and add your keys (Tavily for search, Slack App Tokens for the bot).

5. **Start Local Models:**
   Ensure Ollama is running locally with the required models:
   ```bash
   ollama run qwen2.5:3b  # Fast agent tasks
   ollama run qwen2.5:7b  # Deep full-pipeline tasks
   ```

## 🎮 Usage

### Via Slack
Start the bot using the included batch file (Windows: double-click `start_agent.bat`) or via CLI:
```bash
python main.py --slack
```
*   `@AGENT101 What is the market size of AI?` (Quick Answer)
*   `@AGENT101 /legal What are the data privacy laws in the EU?` (Single Agent)
*   `@AGENT101 /gtm Analyze a B2B SaaS launch` (4-Agent Pipeline)
*   `@AGENT101 /full Evaluate acquiring a logistics startup` (8-Agent Pipeline)

### Via CLI
```bash
# Single agent
python main.py --agent marketing --agent-task "Marketing strategy for AI app"

# Full 8-agent pipeline
python main.py --full "Acquisition of a FinTech startup"

# Custom pipeline
python main.py --pipeline "research,legal,finance,manager" --pipeline-task "Expand into EU market"
```

## 📁 Architecture
*   `agents/`: Individual agent definitions and behaviors.
*   `tasks/`: Task templates with strict formatting rules.
*   `config/`: YAML-based agent personas and prompts.
*   `interfaces/`: CLI and Slack bot adapters.
*   `memory/`: ChromaDB vector storage and SQLite task logging.
