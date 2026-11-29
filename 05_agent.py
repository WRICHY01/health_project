import os
import json
import requests
from typing import Optional
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("HEALTHCARE_API_URL")
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

@tool
def get_board_analysis_section(section: str) -> str:
    """
    Retrieves precomputed board-level findings from the healthcare dataset.
    Valid values for 'section':
    - '1_acute_care_shock' (ICU occupancy, ED 4-hour waits, respiratory illness)
    - '2_elective_backlog' (2019 vs 2021 waits, Nordic/Germany trajectories, UK vs EU)
    - '3_health_spending' (UK vs EU per-capita spending)
    - '4_workforce_strain' (staff burnout peak, vacancy vs burnout correlation, UK vs EU/HIC)
    - '5_disease_trends' (cardiovascular, diabetes, cancer incidence trends)
    - 'top_10_strained_systems' (most strained regions overall)
    """
    resp = requests.get(f"{API_BASE_URL}/findings/{section}", timeout=10)
    if resp.status_code != 200:
        return f"API Error ({resp.status_code}): {resp.text}"
    return json.dumps(resp.json(), indent=2)


@tool
def query_top_strained_regions(
    limit: int = 5,
    country: Optional[str] = None,
    phase: Optional[str] = None,
) -> str:
    """
    Ranks regional health systems by Strain Index (0-100 scale, higher means worse strain).
    Optional filters:
    - country: exact country name (e.g. 'United Kingdom', 'Germany', 'Sweden')
    - phase: 'Pre-Pandemic', 'Acute Pandemic', 'Recovery', or 'Post-Pandemic'
    """
    params = {"limit": limit}
    if country:
        params["country"] = country
    if phase:
        params["phase"] = phase

    resp = requests.get(f"{API_BASE_URL}/strain/top", params=params, timeout=10)
    if resp.status_code != 200:
        return f"API Error ({resp.status_code}): {resp.text}"
    return json.dumps(resp.json(), indent=2)


@tool
def inspect_health_system_trajectory(system_id: int) -> str:
    """
    Fetches the full quarterly performance and workforce history (2018 Q1 to 2024 Q4)
    for a specific regional health system using its integer system_id.
    """
    resp = requests.get(f"{API_BASE_URL}/regions/{system_id}", timeout=10)
    if resp.status_code != 200:
        return f"API Error ({resp.status_code}): {resp.text}"
    return json.dumps(resp.json(), indent=2)


@tool
def simulate_policy_what_if(
    system_id: int,
    nurses_pct_change: float = 0.0,
    beds_pct_change: float = 0.0,
    vacancy_pct_point_change: float = 0.0,
) -> str:
    """
    Runs the RandomForest ML simulator for a specific health system's latest quarter
    to predict how changing nurses (%), hospital beds (%), or vacancy rate (percentage points)
    impacts elective waiting times in weeks.
    """
    payload = {
        "system_id": system_id,
        "nurses_pct_change": nurses_pct_change,
        "beds_pct_change": beds_pct_change,
        "vacancy_pct_point_change": vacancy_pct_point_change,
    }
    resp = requests.post(f"{API_BASE_URL}/simulate/what-if", json=payload, timeout=10)
    if resp.status_code != 200:
        return f"API Error ({resp.status_code}): {resp.text}"
    return json.dumps(resp.json(), indent=2)


SYSTEM_PROMPT = """You are a senior healthcare operations analyst briefing a regional health authority board.
Rules:
1. Always call the provided tools to retrieve exact numbers before answering. Never guess metrics.
2. Cite exact figures, quarters, and system IDs in every answer.
3. Explicitly note key methodological caveats when relevant:
   - Dataset covers 212 fictional regional health systems across 32 countries (2018 Q1 - 2024 Q4).
   - Mortality, cardiovascular prevalence, and cancer incidence are crude all-age rates (not age-standardised), whereas diabetes prevalence is age-adjusted.
   - Correlation between vacancy rates and burnout does not automatically prove single-factor causation.
4. Keep responses structured, concise, and actionable for procurement and capacity leaders."""


def build_agent():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    tools = [
        get_board_analysis_section,
        query_top_strained_regions,
        inspect_health_system_trajectory,
        simulate_policy_what_if,
    ]
    return create_react_agent(llm, tools=tools, prompt=SYSTEM_PROMPT)


def ask_analyst(agent, question: str):
    print(f"\nUSER QUESTION: {question}")
    print("-" * 60)
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    final_answer = result["messages"][-1].content
    print(final_answer)
    print("=" * 60)


if __name__ == "__main__":
    analyst_agent = build_agent()

    # Demo 1: Board summary question
    ask_analyst(
        analyst_agent,
        "How did UK health spending per capita compare to EU member countries overall and year by year?",
    )

    # Demo 2: Multi-step lookup + ML What-If Simulation
    ask_analyst(
        analyst_agent,
        "Find the top strained region in the United Kingdom overall, then simulate what happens to its elective wait time if we increase nurses by 20% and cut vacancies by 5 percentage points.",
    )