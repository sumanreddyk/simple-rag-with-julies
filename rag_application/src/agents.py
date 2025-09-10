import os
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.core.embeddings import LangchainEmbedding
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.memory import ConversationBufferMemory
from langfuse import Langfuse
from langfuse.callback import CallbackHandler

load_dotenv()

# Langfuse initialization
langfuse = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST"),
)
langfuse_callback_handler = CallbackHandler()

# Get the directory of the current script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Go up one level to the 'rag_application' directory
BASE_DIR = os.path.dirname(SCRIPT_DIR)
DB_DIR = os.path.join(BASE_DIR, "lancedb")

class ResearchResult(BaseModel):
    query: str
    retrieved_documents: List[str]

def load_index():
    """Load the LlamaIndex index."""
    vector_store = LanceDBVectorStore(uri=DB_DIR)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Configure embeddings
    embeddings = LangchainEmbedding(
        OllamaEmbeddings(model=os.getenv("OLLAMA_MODEL"), base_url=os.getenv("OLLAMA_BASE_URL"))
    )

    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embeddings)
    return index

def researcher_agent(query: str) -> ResearchResult:
    """
    The researcher agent.

    This agent takes a query, retrieves relevant documents from the vector store,
    and returns them in a Pydantic model.
    """
    index = load_index()
    retriever = index.as_retriever()
    retrieved_nodes = retriever.retrieve(query)

    retrieved_documents = [node.get_content() for node in retrieved_nodes]

    return ResearchResult(query=query, retrieved_documents=retrieved_documents)

class WriterAgent:
    def __init__(self):
        self.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

        prompt_template = """
        You are a master writer. You will be given a question, the results of a research, and the chat history.
        Your task is to formulate a well-written and comprehensive answer to the question based on the research results and the chat history.

        Chat History: {chat_history}
        Question: {question}
        Research Results: {research_results}

        Final Answer:
        """
        prompt = PromptTemplate(
            input_variables=["chat_history", "question", "research_results"], template=prompt_template
        )
        llm = ChatGroq(temperature=0, model_name="mixtral-8x7b-32768", groq_api_key=os.getenv("GROQ_API_KEY"))

        self.chain = prompt | llm | StrOutputParser()

    def invoke(self, question: str, research_results: List[str]):
        chat_history = self.memory.load_memory_variables({})["chat_history"]

        inputs = {
            "question": question,
            "research_results": research_results,
            "chat_history": chat_history,
        }

        result = self.chain.invoke(inputs, config={"callbacks": [langfuse_callback_handler]})

        self.memory.save_context({"question": question}, {"output": result})

        return result

def main():
    """Main function to demonstrate the multi-agent system."""
    writer_agent = WriterAgent()

    while True:
        try:
            question = input("You: ")
            if question.lower() in ["exit", "quit"]:
                break

            # Agent 1: Researcher
            research_results = researcher_agent(question)

            # Agent 2: Writer
            final_answer = writer_agent.invoke(
                question=research_results.query,
                research_results=research_results.retrieved_documents
            )

            print("AI:", final_answer)

        except (EOFError, KeyboardInterrupt):
            break
    print("\nConversation ended.")

if __name__ == '__main__':
    # main()
    pass
