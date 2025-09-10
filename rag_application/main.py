from fastapi import FastAPI
from pydantic import BaseModel
from src.agents import researcher_agent, WriterAgent
import os

app = FastAPI(
    title="RAG Application",
    description="A simple RAG application using Langchain, LlamaIndex, and FastAPI.",
    version="0.1.0",
)

class QueryRequest(BaseModel):
    query: str

@app.on_event("startup")
async def startup_event():
    """Create the writer agent on startup."""

    db_dir = os.path.join(os.path.dirname(__file__), "lancedb")
    if not os.path.exists(db_dir):
        from src.rag_pipeline import main as run_rag_pipeline
        print("Creating vector store...")
        run_rag_pipeline()
        print("Vector store created.")

    app.state.writer_agent = WriterAgent()


@app.post("/query", tags=["RAG"])
async def query_chain(request: QueryRequest):
    """
    Query the multi-agent RAG system.

    This endpoint accepts a query, passes it to the researcher agent,
    then to the writer agent, and returns the final answer.
    """
    writer_agent = app.state.writer_agent
    if not writer_agent:
        return {"error": "Writer agent not initialized. Please wait a moment and try again."}

    # Agent 1: Researcher
    research_results = researcher_agent(request.query)

    # Agent 2: Writer
    final_answer = writer_agent.invoke(
        question=research_results.query,
        research_results=research_results.retrieved_documents
    )

    return {"answer": final_answer, "retrieved_documents": research_results.retrieved_documents}

@app.get("/", tags=["General"])
async def read_root():
    """
    Root endpoint with a welcome message.
    """
    return {"message": "Welcome to the RAG application! Go to /docs to see the API documentation."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
