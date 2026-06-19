import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import TextLoader, WebBaseLoader
from bs4 import BeautifulSoup
from dotenv import load_dotenv
load_dotenv()

def load_textfile():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(b"This is a sample text file for testing the TextLoader.")
        temp_file_path = temp_file.name
    try:
        loader = TextLoader(temp_file_path)
        documents = loader.load()

        for doc in documents:
            print(f"Document content: {doc.page_content}")
            print(f"Metadata: {doc.metadata}")
    finally:
        os.remove(temp_file_path)

def load_webpage():
    url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
    loader = WebBaseLoader([url])
    documents = loader.load()
    for doc in documents:
        print(f"Document content: {doc.page_content}")
        print(f"Metadata: {doc.metadata}")

if __name__ == "__main__":
    #load_textfile()
    load_webpage()