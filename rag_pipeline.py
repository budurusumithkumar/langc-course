
from langchain.chat_models import init_chat_model
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda, Runnable
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv

load_dotenv()


class DocumentQA:

    def __init__(self):
        self.embedding_model = OllamaEmbeddings(model = "nomic-embed-text")
        self.vectorStore = self.splitAndEmbed(self.load_textfile())
        print(f"len of vector store {self.vectorStore._collection.count()}")

        self.retreiver = self.store_retreiver()
        self.llm = init_chat_model("gpt-oss:120b-cloud", temperature=0.9, model_provider="ollama")
        self.chain = self.get_chain()


    # load the texfile
    def load_textfile(self) -> List[Document]:
        loader = TextLoader("./docs/ragexample.txt")
        documents = loader.load()
        return documents

    # chunk the documents and store in vectorstore
    def splitAndEmbed(self, documents: List[Document]): 
        spliter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = spliter.split_documents(documents)

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model
        )
        return vectorstore

    def store_retreiver(self):
        return self.vectorStore.as_retriever(search_kwargs={"k":3})
    
    def get_prompt(self):
        return ChatPromptTemplate.from_template(
            """
Answser based on the context. Rate your confindence (high/medium/low).

context:{context}
question:{question}
Format: [Confidence: X] Answer
"""
        )

    def format_docs(self, docs):
        return "\n".join(d.page_content for d in docs)

    def get_chain(self) -> Runnable :
        return (
            {
                "context": self.retreiver | self.format_docs,
                "question": RunnablePassthrough()
            }
            | self.get_prompt()
            | self.llm
            | StrOutputParser()
        )
    def ask(self, question: str) -> str : 
        return self.chain.invoke(question)

if __name__ == "__main__":
    documentQA = DocumentQA()
    result = documentQA.ask("What is langchain?")
    print(result)