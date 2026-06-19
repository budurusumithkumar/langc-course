from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from dotenv import load_dotenv
import tempfile
import shutil


load_dotenv()

embedding_model = OllamaEmbeddings(model="nomic-embed-text")


SAMPLE_DOC = [

    Document(

        page_content="Flutter is Google's open-source UI framework for building natively compiled mobile, web, and desktop applications from a single codebase.",

        metadata={"category": "flutter", "source": "knowledge_base"}

    ),

    Document(

        page_content="LangGraph is a framework for building stateful, multi-agent AI applications using large language models.",

        metadata={"category": "ai", "source": "knowledge_base"}

    ),

    Document(

        page_content="Vector databases store embeddings and enable semantic search by comparing vector similarity instead of keyword matching.",

        metadata={"category": "rag", "source": "knowledge_base"}

    ),

    Document(

        page_content="A Semantic Code Graph represents relationships between classes, functions, modules, and dependencies within a software project.",

        metadata={"category": "architecture", "source": "kritq"}

    ),

    Document(

        page_content="Retrieval-Augmented Generation combines information retrieval with LLM generation to provide accurate and context-aware responses.",

        metadata={"category": "rag", "source": "knowledge_base"}

    ),

]

def chroma_basic():
    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOC,
            embedding=embedding_model,
            persist_directory=tmpdir
        )

        query = "what is langgraph"
        results = vectorstore.similarity_search_with_score(query=query,k=2)
        print(results)

if __name__ == "__main__":
    chroma_basic()