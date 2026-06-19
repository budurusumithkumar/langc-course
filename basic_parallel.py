from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain_core.runnables import (
    RunnableParallel,
    RunnableSequence, 
    RunnableLambda,
    RunnablePassthrough
)

load_dotenv()

model = init_chat_model("gpt-oss:120b-cloud", temperature=0.9, model_provider="ollama")
parser = StrOutputParser()

def demo_parallel_chain():
    summary_prompt = ChatPromptTemplate.from_template("Summarize the following text in two sentences: {text}")
    sentiment_prompt = ChatPromptTemplate.from_template("Analyze the sentiment of the following text: {text}")
    keywords_prompt = ChatPromptTemplate.from_template("Extract the key words from the following text: {text}")
    
    parallel_chain = RunnableParallel(
        summary = summary_prompt | model | parser,
        sentiment = sentiment_prompt | model | parser,
        keywords = keywords_prompt | model | parser
    )
    input = {"text": "LangChain is a powerful framework for building applications with language models. It provides a simple interface for chaining together different components, such as prompts, models, and output parsers. With LangChain, you can easily create complex applications that leverage the capabilities of language models."}
    results = parallel_chain.invoke(input)
    print("Summary:", results["summary"])
    print("Sentiment:", results["sentiment"])
    print("Keywords:", results["keywords"])


def demo_passthrough_chain():
    """A chain that demonstrates passthrough functionality"""
    prompt = ChatPromptTemplate.from_template(
        """"original question": {question}\n\n",
        "context": {context}\n\n",
        "Answert the question based on the context provided."""
    )

    def fake_retriever(input):
        return "Langchain is created by Harrison Chase in 2022"
    
    chain = (RunnableParallel(
        context = RunnableLambda(fake_retriever),
        question = RunnablePassthrough()
    )
    | RunnableLambda(
        lambda x: {"context": x["context"],
                   "question": x["question"]["question"]}
    )
    | prompt
    | model
    | parser
    )
    input = {"question": "Who created LangChain?"}
    result = chain.invoke(input)
    print("Answer:", result)

if __name__ == "__main__":
    #demo_parallel_chain()
    demo_passthrough_chain()
