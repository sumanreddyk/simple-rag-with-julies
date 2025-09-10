import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.core.embeddings import LangchainEmbedding
from langchain_ollama.embeddings import OllamaEmbeddings

load_dotenv()

# Get the directory of the current script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Go up one level to the 'rag_application' directory
BASE_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_DIR = os.path.join(BASE_DIR, "lancedb")

def create_vector_store():
    """Create a vector store using LlamaIndex and LanceDB."""

    # Load documents
    documents = SimpleDirectoryReader(DATA_DIR).load_data()

    # Configure embeddings
    embeddings = LangchainEmbedding(
        OllamaEmbeddings(model=os.getenv("OLLAMA_MODEL"), base_url=os.getenv("OLLAMA_BASE_URL"))
    )

    # Create vector store
    vector_store = LanceDBVectorStore(uri=DB_DIR, mode="overwrite")

    # Create storage context
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Create index
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, embed_model=embeddings
    )

    return index

def main():
    """Main function to run the RAG pipeline."""
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print(f"Data directory '{DATA_DIR}' is empty or does not exist.")
        print("Please add some documents to the data directory before running the pipeline.")
        # Create a dummy file for the user
        dummy_file_path = os.path.join(DATA_DIR, "dummy.docx")
        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR)
        with open(dummy_file_path, "w") as f:
            f.write("This is a test document.\n")
            f.write("Langchain is a framework for developing applications powered by language models.\n")
            f.write("LlamaIndex is a data framework for LLM applications to ingest, structure, and access private or domain-specific data.\n")
        print(f"Created a dummy file at '{dummy_file_path}'")


    index = create_vector_store()
    print("Vector store and index created successfully.")

if __name__ == "__main__":
    main()
