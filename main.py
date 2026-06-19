from dotenv import load_dotenv
from importlib.metadata import version
from langchain_ollama import ChatOllama


load_dotenv()

core_version = version("langchain-core")
graph_version = version("langgraph")
chat_ollama_version = version("langchain-ollama")

print(f"langchain-core version: {core_version}")
print(f"langgraph version: {graph_version}")
print(f"langchain-ollama version: {chat_ollama_version}")



def main():
    llm=ChatOllama(model="gpt-oss:120b-cloud", temperature=0.9)
    response = llm.invoke("What is the capital of France?")
    print("Hello from langc-course!", response.content)


if __name__ == "__main__":
    main()
