# Simple RAG Application

This is a simple Retrieval-Augmented Generation (RAG) application built with Langchain, LlamaIndex, FastAPI, and other frameworks. It uses a multi-agent approach to provide a conversational interface for querying documents.

## Features

-   **Multi-Agent System**: A researcher agent retrieves documents and a writer agent generates responses.
-   **Conversational Interface**: Chat with your documents.
-   **Local LLM Support**: Uses a local Ollama instance for language model inference.
-   **Tracing**: Integrated with Langfuse for tracing and observability.
-   **Memory**: The writer agent remembers the context of the conversation.
-   **FastAPI Backend**: Exposes the RAG chain via a REST API.

## Project Structure

```
rag_application/
├── data/
│   └── dummy.docx
├── src/
│   ├── __init__.py
│   ├── agents.py
│   └── rag_pipeline.py
├── tests/
│   ├── __init__.py
│   └── test_main.py
├── .env
├── main.py
├── README.md
└── requirements.txt
```

-   `data/`: Contains the documents to be indexed.
-   `src/`: Contains the main source code for the application.
-   `src/rag_pipeline.py`: Script to create the vector store from the documents using LlamaIndex.
-   `src/agents.py`: Defines the researcher and writer agents. The writer agent has memory.
-   `tests/`: Contains the tests for the application.
-   `.env`: Environment variables file.
-   `main.py`: FastAPI application to serve the RAG chain.
-   `README.md`: This file.
-   `requirements.txt`: Python dependencies.

## Setup and Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd rag_application
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Set up your environment variables:**
    -   Create a `.env` file in the `rag_application` directory.
    -   Fill in the required values for `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `GROQ_API_KEY`, `OLLAMA_MODEL`, and `OLLAMA_BASE_URL`. You can use the following as a template:
        ```
        # Langfuse
        LANGFUSE_PUBLIC_KEY="your_langfuse_public_key"
        LANGFUSE_SECRET_KEY="your_langfuse_secret_key"
        LANGFUSE_HOST="http://localhost:3000"

        # Groq
        GROQ_API_KEY="your_groq_api_key"

        # Ollama
        OLLAMA_MODEL="llama2"
        OLLAMA_BASE_URL="http://localhost:11434"
        ```

## Running the Application

1.  **Start the FastAPI server:**
    ```bash
    uvicorn main:app --reload
    ```
    The application will be available at `http://localhost:8000`.

2.  **Create the vector store:**
    -   The first time you run the application, it will automatically create the vector store from the documents in the `data` directory. You can also run the `rag_pipeline.py` script manually:
        ```bash
        python3 src/rag_pipeline.py
        ```

3.  **Query the application:**
    -   You can use the automatically generated FastAPI documentation at `http://localhost:8000/docs` to interact with the API.
    -   Alternatively, you can use `curl`:
        ```bash
        curl -X POST "http://localhost:8000/query" -H "Content-Type: application/json" -d '{"query": "What is Langchain?"}'
        ```

## Running the Tests

To run the tests, use `pytest`:

```bash
pytest
```

**Note:** The tests that require a running Ollama instance are skipped by default. To run them, you will need to have a local Ollama instance running and properly configured in your `.env` file. You can then remove the `@pytest.mark.skip` decorator from the tests in `tests/test_main.py`.
