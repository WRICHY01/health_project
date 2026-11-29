import os
import json
import requests
from typing import Optional
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

# Defaults to the local API so /ask works without extra setup
API_BASE_URL = os.getenv("HEALTHCARE_API_URL", "http://127.0.0.1:8000")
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
    Runs the trained ML simulator for a specific health system's latest quarter
    to predict how changing nurses (%), hospital beds (%), or vacancy rate (percentage points)
    is associated with elective waiting times in weeks. Results are predicted associations
    from historical patterns, not guaranteed causal effects.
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


@tool
def get_scorecard_summary() -> str:
    """
    Headline recovery and efficiency numbers across all systems: how many have Recovered,
    are Recovering or are Still strained, how many are High/Low efficiency, and how many spend
    above the median but get weak results (resources not translating into outcomes).
    """
    resp = requests.get(f"{API_BASE_URL}/scorecard/summary", timeout=10)
    if resp.status_code != 200:
        return f"API Error ({resp.status_code}): {resp.text}"
    return json.dumps(resp.json(), indent=2)


@tool
def query_scorecard(
    country: Optional[str] = None,
    recovery_status: Optional[str] = None,
    efficiency_label: Optional[str] = None,
    high_spend_weak_results: Optional[bool] = None,
    limit: int = 10,
) -> str:
    """
    Lists health systems with recovery_pct (100 = back to pre-pandemic strain, 0 = no recovery)
    and efficiency_percentile (higher = better outcomes than peers with similar resources).
    Filters: country (exact name); recovery_status ('Recovered', 'Recovering', 'Still strained');
    efficiency_label ('High efficiency', 'As expected', 'Low efficiency');
    high_spend_weak_results (true = above-median spend but bottom-quarter efficiency).
    """
    params = {"limit": limit}
    if country:
        params["country"] = country
    if recovery_status:
        params["recovery_status"] = recovery_status
    if efficiency_label:
        params["efficiency_label"] = efficiency_label
    if high_spend_weak_results is not None:
        params["high_spend_weak_results"] = str(high_spend_weak_results).lower()
    resp = requests.get(f"{API_BASE_URL}/scorecard", params=params, timeout=10)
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
   - What-if simulation results are predicted associations from historical data, holding other factors constant, not guaranteed causal effects. Always say this when reporting a simulation.
   - Efficiency compares each system with peers that have similar spend, doctors, nurses and beds. It flags systems whose resources are not translating into outcomes; it is not proof of mismanagement.
   - Recovery is 100% when a system is back to pre-pandemic strain and 0% when it is no better than its worst pandemic quarter.
4. Keep responses structured, concise, and actionable for procurement and capacity leaders."""


def build_agent():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    tools = [
        get_board_analysis_section,
        query_top_strained_regions,
        inspect_health_system_trajectory,
        simulate_policy_what_if,
        get_scorecard_summary,
        query_scorecard,
    ]
    return create_react_agent(llm, tools=tools, prompt=SYSTEM_PROMPT)


def answer_question(agent, question: str) -> str:
    """Runs the agent and returns the final answer as plain text (used by POST /ask)."""
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    content = result["messages"][-1].content
    # Gemini sometimes returns a list of content blocks instead of a string
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return content


def ask_analyst(agent, question: str):
    print(f"\nUSER QUESTION: {question}")
    print("-" * 60)
    print(answer_question(agent, question))
    print("=" * 60)


if __name__ == "__main__":
    analyst_agent = build_agent()
    ask_analyst(
        analyst_agent,
        "How did UK health spending per capita compare to EU member countries overall and year by year?",
    )
    ask_analyst(
        analyst_agent,
        "Find the top strained region in the United Kingdom overall, then simulate what happens to its elective wait time if we increase nurses by 20% and cut vacancies by 5 percentage points.",
    )



# import os
# import json
# import requests
# from typing import Optional
# from langchain_core.tools import tool
# from langchain_core.messages import HumanMessage
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langgraph.prebuilt import create_react_agent
# from dotenv import load_dotenv

# load_dotenv()

# # Defaults to the local API so /ask works without extra setup
# API_BASE_URL = os.environ["HEALTHCARE_API_URL"]
# GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]


# @tool
# def get_board_analysis_section(section: str) -> str:
#     """
#     Retrieves precomputed board-level findings from the healthcare dataset.
#     Valid values for 'section':
#     - '1_acute_care_shock' (ICU occupancy, ED 4-hour waits, respiratory illness)
#     - '2_elective_backlog' (2019 vs 2021 waits, Nordic/Germany trajectories, UK vs EU)
#     - '3_health_spending' (UK vs EU per-capita spending)
#     - '4_workforce_strain' (staff burnout peak, vacancy vs burnout correlation, UK vs EU/HIC)
#     - '5_disease_trends' (cardiovascular, diabetes, cancer incidence trends)
#     - 'top_10_strained_systems' (most strained regions overall)
#     """
#     resp = requests.get(f"{API_BASE_URL}/findings/{section}", timeout=10)
#     if resp.status_code != 200:
#         return f"API Error ({resp.status_code}): {resp.text}"
#     return json.dumps(resp.json(), indent=2)


# @tool
# def query_top_strained_regions(
#     limit: int = 5,
#     country: Optional[str] = None,
#     phase: Optional[str] = None,
# ) -> str:
#     """
#     Ranks regional health systems by Strain Index (0-100 scale, higher means worse strain).
#     Optional filters:
#     - country: exact country name (e.g. 'United Kingdom', 'Germany', 'Sweden')
#     - phase: 'Pre-Pandemic', 'Acute Pandemic', 'Recovery', or 'Post-Pandemic'
#     """
#     params = {"limit": limit}
#     if country:
#         params["country"] = country
#     if phase:
#         params["phase"] = phase

#     resp = requests.get(f"{API_BASE_URL}/strain/top", params=params, timeout=10)
#     if resp.status_code != 200:
#         return f"API Error ({resp.status_code}): {resp.text}"
#     return json.dumps(resp.json(), indent=2)


# @tool
# def inspect_health_system_trajectory(system_id: int) -> str:
#     """
#     Fetches the full quarterly performance and workforce history (2018 Q1 to 2024 Q4)
#     for a specific regional health system using its integer system_id.
#     """
#     resp = requests.get(f"{API_BASE_URL}/regions/{system_id}", timeout=10)
#     if resp.status_code != 200:
#         return f"API Error ({resp.status_code}): {resp.text}"
#     return json.dumps(resp.json(), indent=2)


# @tool
# def simulate_policy_what_if(
#     system_id: int,
#     nurses_pct_change: float = 0.0,
#     beds_pct_change: float = 0.0,
#     vacancy_pct_point_change: float = 0.0,
# ) -> str:
#     """
#     Runs the trained ML simulator for a specific health system's latest quarter
#     to predict how changing nurses (%), hospital beds (%), or vacancy rate (percentage points)
#     is associated with elective waiting times in weeks. Results are predicted associations
#     from historical patterns, not guaranteed causal effects.
#     """
#     payload = {
#         "system_id": system_id,
#         "nurses_pct_change": nurses_pct_change,
#         "beds_pct_change": beds_pct_change,
#         "vacancy_pct_point_change": vacancy_pct_point_change,
#     }
#     resp = requests.post(f"{API_BASE_URL}/simulate/what-if", json=payload, timeout=10)
#     if resp.status_code != 200:
#         return f"API Error ({resp.status_code}): {resp.text}"
#     return json.dumps(resp.json(), indent=2)


# SYSTEM_PROMPT = """You are a senior healthcare operations analyst briefing a regional health authority board.
# Rules:
# 1. Always call the provided tools to retrieve exact numbers before answering. Never guess metrics.
# 2. Cite exact figures, quarters, and system IDs in every answer.
# 3. Explicitly note key methodological caveats when relevant:
#    - Dataset covers 212 fictional regional health systems across 32 countries (2018 Q1 - 2024 Q4).
#    - Mortality, cardiovascular prevalence, and cancer incidence are crude all-age rates (not age-standardised), whereas diabetes prevalence is age-adjusted.
#    - Correlation between vacancy rates and burnout does not automatically prove single-factor causation.
#    - What-if simulation results are predicted associations from historical data, holding other factors constant, not guaranteed causal effects. Always say this when reporting a simulation.
# 4. Keep responses structured, concise, and actionable for procurement and capacity leaders."""


# def build_agent():
#     llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
#     tools = [
#         get_board_analysis_section,
#         query_top_strained_regions,
#         inspect_health_system_trajectory,
#         simulate_policy_what_if,
#     ]
#     return create_react_agent(llm, tools=tools, prompt=SYSTEM_PROMPT)


# def answer_question(agent, question: str) -> str:
#     """Runs the agent and returns the final answer as plain text (used by POST /ask)."""
#     result = agent.invoke({"messages": [HumanMessage(content=question)]})
#     content = result["messages"][-1].content
#     # Gemini sometimes returns a list of content blocks instead of a string, very annoying..
#     if isinstance(content, list):
#         content = "".join(
#             part.get("text", "") if isinstance(part, dict) else str(part) for part in content
#         )
#     return content


# def ask_analyst(agent, question: str):
#     print(f"\nUSER QUESTION: {question}")
#     print("-" * 60)
#     print(answer_question(agent, question))
#     print("=" * 60)


# if __name__ == "__main__":
#     analyst_agent = build_agent()
#     ask_analyst(
#         analyst_agent,
#         "How did UK health spending per capita compare to EU member countries overall and year by year?",
#     )
#     ask_analyst(
#         analyst_agent,
#         "Find the top strained region in the United Kingdom overall, then simulate what happens to its elective wait time if we increase nurses by 20% and cut vacancies by 5 percentage points.",
#     )