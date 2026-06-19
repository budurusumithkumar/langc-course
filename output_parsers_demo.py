from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

prompt = ChatPromptTemplate.from_template("Write a poem about {topic}")

model = ChatOllama(model="gpt-oss:120b-cloud", temperature=0.9)
parser = StrOutputParser()

chain = prompt | model | parser
response = chain.invoke({"topic": "nature"})
print(type(response))