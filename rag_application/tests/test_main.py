import pytest
from fastapi.testclient import TestClient
from ..main import app

client = TestClient(app)

def test_read_root():
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the RAG application! Go to /docs to see the API documentation."}

@pytest.mark.skip(reason="This test requires a running Ollama instance and a populated vector store.")
def test_query_chain():
    """Test the /query endpoint."""
    response = client.post("/query", json={"query": "What is Langchain?"})
    assert response.status_code == 200
    assert "answer" in response.json()
    assert "retrieved_documents" in response.json()
    assert isinstance(response.json()["answer"], str)
    assert isinstance(response.json()["retrieved_documents"], list)

@pytest.mark.skip(reason="This test requires a running Ollama instance and a populated vector store.")
def test_query_chain_followup():
    """Test the /query endpoint with a follow-up question."""
    # First question
    response = client.post("/query", json={"query": "What is Langchain?"})
    assert response.status_code == 200
    assert "answer" in response.json()

    # Follow-up question
    response = client.post("/query", json={"query": "Can you tell me more about it?"})
    assert response.status_code == 200
    assert "answer" in response.json()
    assert isinstance(response.json()["answer"], str)
