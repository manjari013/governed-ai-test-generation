"""
pipeline.py — Requirement-to-JIRA test case generation agent.

Classifies an automotive IVI requirement into a fixed feature-area taxonomy,
routes it (or flags it for manual triage), generates a structured test case,
attaches traceability, and converts the result into a real Jira issue —
created in a "pending review" state, never pre-approved.

See README.md for architecture, ablation findings, and known limitations.
"""

# ============================================================
# 1. Imports
# ============================================================
import os
import json
import requests
from requests.auth import HTTPBasicAuth
from pydantic import BaseModel
from typing import List, Literal, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq

# ============================================================
# 2. Configuration / constants
# ============================================================
JIRA_EMAIL = os.environ.get("JIRA_EMAIL")
JIRA_BASE_URL = os.environ.get("JIRA_BASE_URL")
JIRA_PROJECT_KEY = os.environ.get("JIRA_PROJECT_KEY", "MYH")
JIRA_API_TOKEN = os.environ.get("JIRA_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY_GPT")  # standardized name, matches rag_demo.py

FEATURE_AREAS = [
    "Phone", "Bluetooth", "Apple CarPlay", "Android Auto", "E911",
    "Over The Air Updates", "Telematics", "Messages", "User Profile",
    "Bluetooth Audio", "FM Radio", "Sirius XM", "USB Audio", "Settings",
    "Reverse View Camera", "Multi View Camera", "Parking Sensor",
    "Voice Recognition", "Lifecycle Management"
]
FALLBACK = "Needs Manual Triage"
FeatureAreaLiteral = Literal[tuple(FEATURE_AREAS + [FALLBACK])]

REVIEW_LABELS = ["TC-Ready-For-Review", "TC-Approved", "TC-Rejected", "TC-Needs-Rework"]

# ============================================================
# 3. Client setup
# ============================================================
llm = ChatGroq(
    model="openai/gpt-oss-120b",  # llama-3.3-70b-versatile deprecated by Groq, Aug 16 2026
    temperature=0,
    api_key=GROQ_API_KEY,
    max_tokens=2048
)

# ============================================================
# 4. Schemas (dependency order — each class only depends on what's above it)
# ============================================================
class RequirementClassification(BaseModel):
    feature_area: FeatureAreaLiteral

class RoutedRequirement(BaseModel):
    requirement_id: str
    requirement: str
    feature_area: Optional[str]
    status: Literal["routed", "needs_manual_triage"]

class TestStep(BaseModel):
    action: str
    expected_behavior: str

class TestCase(BaseModel):
    objective: str
    priority: Literal["High", "Medium", "Low"]
    preconditions: List[str]
    test_steps: List[TestStep]
    test_data: str

class GeneratedTestCases(BaseModel):
    feature_area: str
    test_cases: List[TestCase]

class TracedTestCases(BaseModel):
    requirement_ids: List[str]
    requirement_text: str
    generated: GeneratedTestCases

# ============================================================
# 5. Prompts
# ============================================================
CLASSIFY_SYSTEM = SystemMessage(
    "You are an automotive IVI requirements classifier.\n"
    "Classify the requirement into exactly one feature area:\n"
    "- Phone: making/receiving calls, contacts, call handling (not the audio path itself)\n"
    "- Bluetooth: BT pairing/connection process itself (not phone calls or audio)\n"
    "- Bluetooth Audio: streaming music/audio over BT (A2DP), not calls\n"
    "- Apple CarPlay / Android Auto: phone-mirroring integration specifically\n"
    "- E911: emergency calling triggered by crash or manual SOS or CAN/MOST signal\n"
    "- Telematics: connected-vehicle services other than E911 (remote start, vehicle health, etc.)\n"
    "- Over The Air Updates: software/firmware update delivery\n"
    "- Messages: SMS/text message reading or sending\n"
    "- User Profile: driver profile switching, personalization settings\n"
    "- FM Radio / Sirius XM / USB Audio: distinct audio SOURCES, classify by which source\n"
    "- Settings: general system settings not tied to a specific feature above\n"
    "- Reverse View Camera / Multi View Camera / Parking Sensor: distinct camera/sensor systems\n"
    "- Voice Recognition: using voice to give a command and checking the resulting behavior\n"
    "- Lifecycle Management: cross-cutting behavior spanning multiple sources or features "
    "around power/ignition-cycle events (e.g. all media sources, 'any active feature,' "
    "general resume/persistence/power-state behavior).\n"
    "If the requirement doesn't clearly fit ANY category above, or could fit multiple "
    "equally well, classify it as 'Needs Manual Triage' rather than guessing.\n"
)

GENERATE_SYSTEM = SystemMessage(
    "You are an automotive IVI test case author. Given a classified requirement, "
    "write exactly 1 test case in the following style:\n\n"
    "- Objective: one line, starting with 'To verify that...'\n"
    "- Preconditions: assume nothing about prior system state — spell out voltage, "
    "ignition state, connected devices, and any relevant prior state explicitly. "
    "Example: 'Head unit is up and running with Voltage >= 13 Volts', 'IGNITION = ON', "
    "'A Phone is connected via Bluetooth HFP and A2DP profiles'.\n"
    "- Test Steps: numbered, concrete UI/system actions.\n"
    "- Expected Behavior: one expected behavior per step, matched 1:1 to the step number.\n"
    "- Test Data: name specific data needed (e.g. 'Phone with 1000 contacts'), or 'None'.\n\n"
    "Category-specific preconditions — include these when relevant to the feature area:\n"
    "- FM Radio: precondition must state 'FM signal is available.'\n"
    "- E911: precondition must state 'E911 phone number is set to test phone number for "
    "Developer Diagnostics.' NEVER write a test step that dials a real emergency number.\n"
)

# ============================================================
# 6. Bound LLM instances
# ============================================================
# method="json_schema" uses Groq's dedicated structured-output mode instead of
# forced tool-calling. openai/gpt-oss-120b intermittently fails forced tool-calling
# (tool_use_failed) despite correct underlying reasoning; json_schema mode resolved
# it. See README Known Limitations for the full diagnosis.
classifier_llm = llm.with_structured_output(RequirementClassification, method="json_schema")
generator_llm = llm.with_structured_output(GeneratedTestCases, method="json_schema")

# ============================================================
# 7. Pipeline functions
# ============================================================
def route_normally(classification: RequirementClassification, requirement_id: str, requirement_text: str) -> RoutedRequirement:
    """Wrap a successful classification into a RoutedRequirement, carrying the real feature_area forward."""
    return RoutedRequirement(
        requirement_id=requirement_id,
        requirement=requirement_text,
        feature_area=classification.feature_area,
        status="routed"
    )

def route_to_triage(requirement_id: str, requirement_text: str) -> RoutedRequirement:
    """Flag a requirement for manual triage. feature_area is deliberately None — never a guess."""
    return RoutedRequirement(
        requirement_id=requirement_id,
        requirement=requirement_text,
        feature_area=None,
        status="needs_manual_triage"
    )

def attach_traceability(routed: RoutedRequirement, generated: GeneratedTestCases) -> TracedTestCases:
    """Combine LLM-generated test cases with the requirement_id assigned upstream, in plain Python (no LLM call)."""
    return TracedTestCases(
        requirement_ids=[routed.requirement_id],
        requirement_text=routed.requirement,
        generated=generated
    )

def generate_test_cases(routed: RoutedRequirement) -> TracedTestCases:
    """Generate a structured test case for a routed requirement. Refuses to run on triage-flagged input."""
    if routed.status != "routed":
        raise ValueError("Cannot generate test cases for a requirement flagged for manual triage.")

    human_msg = HumanMessage(
        f"Requirement: {routed.requirement}\n"
        f"Feature Area: {routed.feature_area}"
    )
    result = generator_llm.invoke([GENERATE_SYSTEM, human_msg])
    return attach_traceability(routed, result)

def text_to_adf(text: str) -> dict:
    """Convert plain multi-line text into Atlassian Document Format (one paragraph block per line)."""
    lines = text.split("\n")
    paragraphs = [
        {"type": "paragraph", "content": [{"type": "text", "text": line}]}
        for line in lines
    ]
    return {"type": "doc", "version": 1, "content": paragraphs}

def convert_test_case_to_jira_payload(tc: TestCase, feature_area: str, requirement_ids: List[str], requirement_text: str) -> dict:
    """Convert a TestCase into a Jira issue-creation payload, ADF-formatted, tagged pending-review."""
    description_text = (
        f"Source Requirement(s): {', '.join(requirement_ids)}\n"
        f"Requirement Text: {requirement_text}\n"
        f"Feature Classification: {feature_area}\n\n"
        f"Preconditions:\n"
        + "\n".join(f"{i}. {p}" for i, p in enumerate(tc.preconditions, start=1))
        + "\n\nTest Steps:\n"
        + "\n".join(
            f"{i}. {step.action} -> {step.expected_behavior}"
            for i, step in enumerate(tc.test_steps, start=1)
        )
        + f"\n\nTest Data: {tc.test_data}"
    )
    description_adf = text_to_adf(description_text)
    review_label = "TC-Ready-For-Review"

    return {
        "fields": {
            "project": {"key": JIRA_PROJECT_KEY},
            "issuetype": {"name": "Task"},
            "summary": tc.objective,
            "description": description_adf,
            "priority": {"name": tc.priority},
            "labels": requirement_ids + [review_label]
        }
    }

def create_jira_issue(payload: dict) -> dict:
    """POST a payload to Jira's issue-creation endpoint. Returns status_code and body (raw text if not JSON)."""
    response = requests.post(
        f"{JIRA_BASE_URL}/rest/api/3/issue",
        auth=HTTPBasicAuth(JIRA_EMAIL, JIRA_API_TOKEN),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        json=payload
    )
    try:
        body = response.json()
    except ValueError:
        body = response.text  # non-JSON response (e.g. a 5xx error page) — don't crash, report it as-is
    return {"status_code": response.status_code, "body": body}

def set_review_status(issue_key: str, new_status: str) -> dict:
    """
    Manually transitions a test case's review label.
    new_status must be one of: TC-Approved, TC-Rejected, TC-Needs-Rework
    This is a HUMAN action — nothing in the pipeline calls this automatically.
    """
    valid_statuses = ["TC-Approved", "TC-Rejected", "TC-Needs-Rework"]
    if new_status not in valid_statuses:
        raise ValueError(f"new_status must be one of {valid_statuses}")

    get_resp = requests.get(
        f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}",
        auth=HTTPBasicAuth(JIRA_EMAIL, JIRA_API_TOKEN),
        headers={"Accept": "application/json"}
    )
    current_labels = get_resp.json()["fields"]["labels"]

    updated_labels = [label for label in current_labels if label not in REVIEW_LABELS] + [new_status]

    update_resp = requests.put(
        f"{JIRA_BASE_URL}/rest/api/3/issue/{issue_key}",
        auth=HTTPBasicAuth(JIRA_EMAIL, JIRA_API_TOKEN),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        json={"fields": {"labels": updated_labels}}
    )
    return {"status_code": update_resp.status_code}

# ============================================================
# 8. Demo / manual run — ONLY executes when this file is run directly,
#    NEVER when imported (e.g. by pytest). This is what stops your
#    test suite from accidentally calling the real LLM or creating
#    real Jira issues every time it runs.
# ============================================================
if __name__ == "__main__":
    requirement_id = "REQ-1048"
    test_req = "The system shall retain the last-tuned FM station after an ignition cycle."
    classification = classifier_llm.invoke([CLASSIFY_SYSTEM, HumanMessage(test_req)])

    if classification.feature_area == "Needs Manual Triage":
        routed = route_to_triage(requirement_id, test_req)
    else:
        routed = route_normally(classification, requirement_id, test_req)

    if routed.status == "routed":
        traced = generate_test_cases(routed)
        print(traced)
    else:
        print("Flagged for manual triage — no test case generated.")
