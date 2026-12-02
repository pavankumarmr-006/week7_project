from fastapi.testclient import TestClient
import task3

client = TestClient(task3.app)

API_HEADERS = {
    "x-api-key": "mysecret123"
}


# Test 1: Health API
def test_health():

    response = client.get("/health")

    assert response.status_code == 200


# Test 2: Wrong API key
def test_wrong_api_key():

    response = client.post(
        "/ask",
        headers={"x-api-key": "wrong"},
        json={"question": "What is leave policy?"}
    )

    assert response.status_code == 401


# Test 3: No search results
def test_no_results(monkeypatch):

    monkeypatch.setattr(task3, "search", lambda q: [])

    response = client.post(
        "/ask",
        headers=API_HEADERS,
        json={"question": "Unknown question"}
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []


# Test 4: Valid citation
def test_valid_citation(monkeypatch):

    monkeypatch.setattr(
        task3,
        "search",
        lambda q: [{
            "text": "Employees get leave according to policy.",
            "metadata": {
                "file_name": "leave_policy.pdf",
                "page": 4
            }
        }]
    )

    monkeypatch.setattr(
        task3,
        "generate_answer",
        lambda q, c: "Follow the leave policy [leave_policy.pdf, p.4]."
    )

    response = client.post(
        "/ask",
        headers=API_HEADERS,
        json={"question": "What is leave policy?"}
    )

    assert response.status_code == 200
    assert "leave_policy.pdf" in response.json()["answer"]


# Test 5: Invalid citation
def test_invalid_citation(monkeypatch):

    monkeypatch.setattr(
        task3,
        "search",
        lambda q: [{
            "text": "Leave policy information.",
            "metadata": {
                "file_name": "leave_policy.pdf",
                "page": 4
            }
        }]
    )

    monkeypatch.setattr(
        task3,
        "generate_answer",
        lambda q, c: "Employees receive 20 days of leave."
    )

    response = client.post(
        "/ask",
        headers=API_HEADERS,
        json={"question": "How many leave days?"}
    )

    assert response.json()["confidence"] == 0.0


# Test 6: Gemini failure
def test_gemini_failure(monkeypatch):

    def fake_search(q):
        return [{
            "text": "Leave policy information.",
            "metadata": {
                "file_name": "leave_policy.pdf",
                "page": 4
            }
        }]

    def fake_gemini(q, c):
        raise Exception("Gemini error")

    monkeypatch.setattr(task3, "search", fake_search)
    monkeypatch.setattr(task3, "generate_answer", fake_gemini)

    response = client.post(
        "/ask",
        headers=API_HEADERS,
        json={"question": "What is leave policy?"}
    )

    assert response.status_code == 500