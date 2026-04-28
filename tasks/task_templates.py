"""
Task Templates — Reusable task definitions for common business operations.
Each function returns a CrewAI Task object configured for a specific use case.
"""
from crewai import Task


def market_research_task(agent, topic: str, context_tasks: list = None) -> Task:
    """Deep web research on a market or topic."""
    return Task(
        description=f"""Conduct comprehensive market research on: {topic}

        Your deliverables:
        1. Market size and growth trends (with cited sources and dates)
        2. Key players and competitive landscape
        3. Recent developments (last 6 months)
        4. Consumer/demand trends
        5. Regulatory environment summary

        FORMAT RULES:
        - Every data point must cite its source URL
        - Mark each finding as: [HIGH CONFIDENCE] / [MEDIUM] / [LOW]
        - If data is unavailable, say "DATA NOT FOUND" — do not guess
        """,
        expected_output=(
            "A structured market research brief with cited sources, "
            "confidence levels, and clear data gaps identified."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def strategy_analysis_task(agent, objective: str, context_tasks: list = None) -> Task:
    """Strategic analysis with frameworks."""
    return Task(
        description=f"""Develop a strategic analysis for: {objective}

        Use the following frameworks where applicable:
        1. SWOT Analysis (Strengths, Weaknesses, Opportunities, Threats)
        2. Porter's Five Forces (if market entry)
        3. Competitive positioning map
        4. Risk matrix (likelihood × impact)

        Your deliverables:
        - Executive summary (3-5 bullet points)
        - Detailed analysis using frameworks above
        - Top 3 strategic recommendations with clear action items
        - Implementation timeline (phases)
        - Success metrics / KPIs
        - Key risks and mitigations

        FORMAT RULES:
        - Use tables for comparative data
        - Each recommendation must have: Action, Owner, Timeline, Cost estimate
        - Ground every insight in data from the research brief
        """,
        expected_output=(
            "A comprehensive strategic analysis report with actionable "
            "recommendations, timeline, and risk assessment."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def financial_analysis_task(agent, subject: str, context_tasks: list = None) -> Task:
    """Financial modeling and projections."""
    return Task(
        description=f"""Build a financial analysis for: {subject}

        Your deliverables:
        1. Revenue projection (3-year, annual breakdown)
           - Base case, optimistic (+20%), pessimistic (-20%)
        2. Cost structure breakdown
        3. ROI / IRR calculation
        4. Break-even analysis
        5. Sensitivity analysis (top 3 variables)

        FORMAT RULES:
        - Present all numbers in tables
        - Label every assumption clearly: [ASSUMPTION: ...]
        - Use the calculator tool for all computations
        - Include currency denomination
        - Round to appropriate precision (no false precision)
        """,
        expected_output=(
            "A financial model with 3-year projections, scenario analysis, "
            "and clearly labeled assumptions in tabular format."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def synthesis_task(agent, objective: str, context_tasks: list = None) -> Task:
    """Manager synthesis — compile all agent outputs into a final report."""
    return Task(
        description=f"""You are synthesizing the final report for: {objective}

        You have received outputs from multiple specialist agents.
        Your job:
        1. Review all inputs for quality and consistency
        2. Flag any contradictions between agent outputs
        3. Compile into a single, executive-ready report

        REPORT STRUCTURE:
        ## Executive Summary
        (5-7 bullet points — the "so what")

        ## Market Overview
        (from Research agent)

        ## Strategic Analysis
        (from Strategy agent)

        ## Financial Projections
        (from Finance agent)

        ## Risk Assessment
        (consolidated from all agents)

        ## Recommended Next Steps
        (prioritized action items with owners and timelines)

        ## Appendix: Data Sources & Assumptions

        QUALITY CHECKS:
        - Are all claims sourced?
        - Do financial projections align with market data?
        - Are there contradictions between agents? (flag them)
        - Is the report actionable (not just descriptive)?
        """,
        expected_output=(
            "A polished, executive-ready report synthesizing all agent "
            "outputs with quality checks and prioritized recommendations."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def marketing_task(agent, objective: str, context_tasks: list = None) -> Task:
    """Go-to-market and marketing strategy analysis."""
    return Task(
        description=f"""Develop a comprehensive marketing strategy for: {objective}

        Your deliverables:
        1. Target audience (ICP — Ideal Customer Profile with demographics, psychographics, pain points)
        2. Channel mix with rationale (organic, paid, content, partnerships, etc.)
        3. Messaging framework (headline, value props, proof points per segment)
        4. Budget allocation breakdown (% per channel)
        5. 90-day execution plan with milestones
        6. KPIs and measurement framework (CAC, LTV, ROAS, conversion rates)

        FORMAT RULES:
        - Use the AARRR framework to structure your analysis (Acquisition → Activation → Retention → Revenue → Referral)
        - Every channel recommendation must include: estimated reach, CPL, and conversion rate
        - Present budget allocation as a table
        - Ground every insight in market data or comparable benchmarks
        """,
        expected_output=(
            "A complete go-to-market strategy with ICP, channel mix, messaging, "
            "budget breakdown, 90-day plan, and KPI framework."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def legal_task(agent, objective: str, context_tasks: list = None) -> Task:
    """Legal and regulatory risk assessment."""
    return Task(
        description=f"""Conduct a legal and regulatory risk assessment for: {objective}

        Your deliverables:
        1. Risk register — table of identified risks, each rated HIGH/MEDIUM/LOW
        2. Relevant regulations and statutes (by name and jurisdiction)
        3. Compliance gaps and required actions
        4. Deal-breakers vs manageable risks (clearly distinguished)
        5. Recommended next steps and items requiring formal legal counsel
        6. Timeline for compliance actions

        FORMAT RULES:
        - Present risks in a table: Risk | Regulation | Jurisdiction | Severity | Action
        - Always cite the specific law/regulation by its official name
        - Use plain English — avoid jargon unless defining it
        - Flag any area where you recommend specialist legal review
        - If a risk is data privacy related, specify GDPR/DPDP/CCPA applicability
        """,
        expected_output=(
            "A structured legal risk assessment with risk register, regulatory "
            "citations, compliance gaps, and prioritized action plan."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def operations_task(agent, objective: str, context_tasks: list = None) -> Task:
    """Operational efficiency and process optimization analysis."""
    return Task(
        description=f"""Conduct an operational analysis for: {objective}

        Your deliverables:
        1. Current-state process map (key steps, handoffs, decision points)
        2. Bottleneck and waste identification (ranked by impact)
        3. Improvement initiatives — each with:
           - Description of change
           - Effort: LOW/MEDIUM/HIGH
           - Impact: cost savings, time saved, quality improvement
           - Implementation timeline
        4. Resource requirements (people, technology, capital)
        5. OKRs for operational improvement (3 objectives, 2-3 KRs each)
        6. Quick wins (implementable within 30 days)

        FORMAT RULES:
        - Quantify every improvement: "saves X hours/week = $Y/year"
        - Rank initiatives in a 2x2 impact/effort matrix
        - Present the implementation roadmap as phases (30/60/90 days)
        - Separate structural changes from process changes from tool changes
        """,
        expected_output=(
            "An operational improvement plan with process analysis, ranked "
            "initiatives, quantified benefits, and phased implementation roadmap."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def product_task(agent, objective: str, context_tasks: list = None) -> Task:
    """Product strategy, roadmap, and feature prioritization."""
    return Task(
        description=f"""Develop a product strategy for: {objective}

        Your deliverables:
        1. User problem statement (Jobs-to-be-Done format)
        2. Product-market fit assessment (evidence for/against)
        3. Feature prioritization using RICE scoring:
           | Feature | Reach | Impact | Confidence | Effort | RICE Score |
        4. MVP scope — what's in, what's explicitly out, and why
        5. Product roadmap (Now / Next / Later)
        6. Success metrics:
           - Activation metric
           - Retention metric
           - Leading indicator (north star metric)
        7. Competitive differentiation — why will users choose this over alternatives?

        FORMAT RULES:
        - Start with the user problem, NOT the solution
        - Use RICE scoring for all features (Reach × Impact × Confidence ÷ Effort)
        - Clearly state what is OUT of scope for MVP and the reason
        - Every success metric must have a measurable target and timeline
        """,
        expected_output=(
            "A product strategy document with JTBD analysis, RICE-scored feature "
            "backlog, MVP definition, Now/Next/Later roadmap, and success metrics."
        ),
        agent=agent,
        context=context_tasks or [],
    )


def custom_task(agent, description: str, expected_output: str = None,
                context_tasks: list = None, human_input: bool = False) -> Task:
    """Create a custom task with freeform description."""
    return Task(
        description=f"""{description}

        CRITICAL OUTPUT RULES — YOU MUST FOLLOW THESE:
        - Write your answer in clear, plain English prose.
        - Do NOT return raw JSON, tool outputs, or API responses.
        - Do NOT include URLs alone — summarize what the source says.
        - Structure your answer with a direct answer first, then supporting details.
        - If a fact has a source, write it inline like: (Source: site.com)
        - Keep the answer concise and human-readable.
        - If you cannot find reliable information, say so clearly.
        """,
        expected_output=expected_output or (
            "A clear, concise plain-English answer with key facts summarized "
            "from sources. No raw JSON. No bare URLs. Human-readable format."
        ),
        agent=agent,
        context=context_tasks or [],
        human_input=human_input,
    )
