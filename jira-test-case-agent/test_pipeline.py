"""
test_pipeline.py — full test suite for pipeline.py.

89% line coverage (remaining 11% is the if __name__ == "__main__" demo
block, deliberately excluded from test execution). Run with:

    pytest test_pipeline.py -v
    pytest --cov=pipeline --cov-report=term-missing test_pipeline.py
"""

import pytest
from unittest.mock import patch, MagicMock
from pipeline import (
    route_to_triage,
    route_normally,
    text_to_adf,
    generate_test_cases,
    set_review_status,
    convert_test_case_to_jira_payload,
    create_jira_issue,
    RequirementClassification,
    RoutedRequirement,
    GeneratedTestCases,
    TestCase,
    TestStep,
)

# ============================================================
# route_to_triage — basic assert, no mocking needed.
# Confirms the "no guessing" design: feature_area is None,
# never a low-confidence guess, when a requirement can't be
# classified cleanly.
# ============================================================
def test_route_to_triage_returns_no_guess():
    result = route_to_triage("REQ-999", "some unrelated requirement")
    assert result.requirement_id == "REQ-999"
    assert result.requirement == "some unrelated requirement"
    assert result.feature_area is None
    assert result.status == "needs_manual_triage"


# ============================================================
# route_normally — basic assert, constructs a RequirementClassification
# directly instead of calling the real classifier LLM.
# ============================================================
classification = RequirementClassification(feature_area="Phone")

def test_route_normally():
    result = route_normally(classification, "REQ-1245", requirement_text="Phone call should be possible")
    assert result.requirement_id == "REQ-1245"
    assert result.requirement == "Phone call should be possible"
    assert result.feature_area == "Phone"
    assert result.status == "routed"


# ============================================================
# text_to_adf — @pytest.mark.parametrize.
# One function, four independently-reported test cases:
# empty string, single line, multi-line, special characters.
# ============================================================
input_string_1 = ""
adf_paragraph_1 = {'type': 'doc', 'version': 1, 'content': [{'type': 'paragraph', 'content': [{'type': 'text', 'text': ''}]}]}
input_string_2 = "abc xyz num num"
adf_paragraph_2 = {'type': 'doc', 'version': 1, 'content': [{'type': 'paragraph', 'content': [{'type': 'text', 'text': 'abc xyz num num'}]}]}
input_string_3 = "abc xyz num num\n zbc2 abc2"
adf_paragraph_3 = {'type': 'doc', 'version': 1, 'content': [{'type': 'paragraph', 'content': [{'type': 'text', 'text': 'abc xyz num num'}]}, {'type': 'paragraph', 'content': [{'type': 'text', 'text': ' zbc2 abc2'}]}]}
input_string_4 = "abc xyz: num num\n zbc2 /abc2"
adf_paragraph_4 = {'type': 'doc', 'version': 1, 'content': [{'type': 'paragraph', 'content': [{'type': 'text', 'text': 'abc xyz: num num'}]}, {'type': 'paragraph', 'content': [{'type': 'text', 'text': ' zbc2 /abc2'}]}]}

@pytest.mark.parametrize("input_string,adf_paragraph", [
    (input_string_1, adf_paragraph_1),
    (input_string_2, adf_paragraph_2),
    (input_string_3, adf_paragraph_3),
    (input_string_4, adf_paragraph_4),
])
def test_text_to_adf(input_string, adf_paragraph):
    result = text_to_adf(input_string)
    assert result == adf_paragraph


# ============================================================
# generate_test_cases — mocking generator_llm.invoke, and
# pytest.raises for the triage guardrail.
# ============================================================
fake_GeneratedTestCases_result = GeneratedTestCases(feature_area="Phone", test_cases=[])

def test_generate_test_cases_routed():
    with patch("pipeline.generator_llm") as mock_llm:
        mock_llm.invoke.return_value = fake_GeneratedTestCases_result

        routed_requirement_ok = RoutedRequirement(
            requirement_id="REQ-1586",
            requirement="The system should be able to store last 25 recent call information",
            feature_area="Phone",
            status="routed"
        )

        traced_testcases = generate_test_cases(routed_requirement_ok)
        assert traced_testcases.requirement_ids == [routed_requirement_ok.requirement_id]
        assert traced_testcases.requirement_text == routed_requirement_ok.requirement
        assert traced_testcases.generated == fake_GeneratedTestCases_result

def test_generate_test_cases_needsmanualtriage():
    # No mocking needed here — the guardrail check happens BEFORE
    # generator_llm.invoke is ever called, so the LLM is never reached.
    routed_requirement_needstriage = RoutedRequirement(
        requirement_id="REQ-1586",
        requirement="The system should be able to ensure that phone does not turn off",
        feature_area=None,
        status="needs_manual_triage"
    )
    with pytest.raises(ValueError):
        generate_test_cases(routed_requirement_needstriage)


# ============================================================
# set_review_status — multi-mock (requests.get + requests.put),
# call_args inspection, and pytest.raises for the invalid-status
# guardrail.
# ============================================================
def test_set_review_status_ValueError():
    with pytest.raises(ValueError):
        set_review_status("MYH-5", "TC is Rejected")

def test_set_review_status_success():
    mock_get_response = MagicMock()
    mock_get_response.json.return_value = {"fields": {"labels": ["REQ-1042", "TC-Ready-For-Review"]}}

    mock_put_response = MagicMock()
    mock_put_response.status_code = 204

    with patch("pipeline.requests.get", return_value=mock_get_response), \
         patch("pipeline.requests.put", return_value=mock_put_response) as mock_put:

        result = set_review_status("MYH-5", "TC-Approved")

        assert result["status_code"] == 204
        sent_labels = mock_put.call_args.kwargs["json"]["fields"]["labels"]
        assert "REQ-1042" in sent_labels          # requirement ID survives
        assert "TC-Ready-For-Review" not in sent_labels  # old review label removed
        assert "TC-Approved" in sent_labels        # new review label added


# ============================================================
# convert_test_case_to_jira_payload — @pytest.fixture for a
# reusable sample TestCase object.
# ============================================================
@pytest.fixture
def sample_test_case():
    return TestCase(
        objective="To verify that the system initiates an emergency call when the SOS button is pressed.",
        priority="High",
        preconditions=[
            "E911 phone number is set to test phone number for Developer Diagnostics.",
            "Head unit is up and running with Voltage >= 13 Volts",
            "IGNITION = ON"
        ],
        test_steps=[
            TestStep(
                action="Press the SOS button.",
                expected_behavior="The system initiates an emergency call to the test phone number."
            )
        ],
        test_data="Test phone number : (937)123-1243"
    )

def test_convert_test_case_to_jira_payload(sample_test_case):
    feature_area = "E911"
    req_list = ["REQ-1558", "REQ-1800"]
    req_str = "System shall initiate an emergency call when the SOS button is pressed"
    payload = convert_test_case_to_jira_payload(sample_test_case, feature_area, req_list, req_str)
    review_label = "TC-Ready-For-Review"

    assert payload["fields"]["project"]["key"] == "MYH"  # pipeline.py's JIRA_PROJECT_KEY default
    assert payload["fields"]["issuetype"]["name"] == "Task"
    assert payload["fields"]["summary"] == sample_test_case.objective
    assert payload["fields"]["priority"]["name"] == sample_test_case.priority
    assert payload["fields"]["labels"] == req_list + [review_label]


# ============================================================
# create_jira_issue — mocking requests.post, two response
# conditions (success + failure), confirming the function
# faithfully reports both rather than only handling the happy path.
# ============================================================
payload = {
    "fields": {
        "project": {"key": "MYH"},
        "issuetype": {"name": "Task"},
        "summary": "To verify that the system initiates an emergency call when the SOS button is pressed.",
        "description": {"type": "doc", "version": 1, "content": []},
        "priority": {"name": "High"},
        "labels": ["REQ-1558", "TC-Ready-For-Review"]
    }
}

def test_create_jira_issue_success():
    mock_post_response = MagicMock()
    mock_post_response.status_code = 201
    mock_post_response.json.return_value = {
        "id": "10005",
        "key": "MYH-6",
        "self": "https://your-site.atlassian.net/rest/api/3/issue/10005"
    }
    with patch("pipeline.requests.post", return_value=mock_post_response):
        result = create_jira_issue(payload)
    assert result["status_code"] == mock_post_response.status_code
    assert result["body"] == mock_post_response.json.return_value

def test_create_jira_issue_failure():
    mock_post_response = MagicMock()
    mock_post_response.status_code = 400
    mock_post_response.json.return_value = {
        "errorMessages": [],
        "errors": {"summary": "Summary is required."}
    }
    with patch("pipeline.requests.post", return_value=mock_post_response):
        result = create_jira_issue(payload)
    assert result["status_code"] == mock_post_response.status_code
    assert result["body"] == mock_post_response.json.return_value
