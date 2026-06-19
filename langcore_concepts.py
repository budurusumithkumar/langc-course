"""
LangChain Core Concepts - LCEL and runnables
"""

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain.chat_models import init_chat_model

load_dotenv()

def demo_basic_chain():
    # Create a prompt template
    prompt_template = ChatPromptTemplate.from_template("You are a helpful assistant. Answer in one sentence {question}")

    # Create an output parser
    output_parser = StrOutputParser()
    # Create an LLM instance
    llm = ChatOllama(model="gpt-oss:120b-cloud", temperature=0.9)


    # Create a runnable that combines the prompt template and output parser
    chain = prompt_template | llm | output_parser

    # Run the runnable with the LLM
    response = chain.invoke({"question": "What is the capital of France?"})
    print("Hello from langc-course!", response)

def demo_batch_execution():
    prompt = ChatPromptTemplate.from_template("Translate to French:{text}")
    parser = StrOutputParser()
    model = ChatOllama(model="gpt-oss:120b-cloud", temperature=0.9)
    chain = prompt | model | parser
    input = [{"text": "Hello, how are you?"}, {"text": "What is your name?"},
             {"text": "Where is the nearest restaurant?"}]
    results = chain.batch(input)
    for test in zip(input, results):
        print(f"Input: {test[0]['text']}=> Output: {test[1]}")

def demo_streaming():
    prompt = ChatPromptTemplate.from_template("Write a story about {topic}")
    parser= StrOutputParser()
    model = ChatOllama(model="gpt-oss:120b-cloud", temperature=0.9)
    chain = prompt | model | parser
    for chunk in chain.stream({"topic": "nature"}):
        print(chunk, end="", flush=True)


def exercise_1():
    prompt = ChatPromptTemplate.from_template("Marketing tagline for product= {product} to audience= {audience}")
    model = init_chat_model("gpt-oss:120b-cloud", temperature=0.9, model_provider="ollama")
    parser = StrOutputParser()
    chain = prompt | model | parser
    input = {"product": "laptop", "audience": "students"}
    result = chain.invoke(input)
    print(f"Input: {input} => Output: {result}")


    
if __name__ == "__main__":
    #demo_batch_execution()
    #demo_streaming()
    exercise_1()