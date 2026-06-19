from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langsmith import traceable, Client
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv
import os

load_dotenv()

if os.getenv("LANGSMITH_TRACING") == "true":
    os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
    os.environ["LANGSMITH_PROJECT_NAME"] = "SmartBot"
    print(f"LangSmith tracing enabled. Project: {os.environ['LANGSMITH_PROJECT_NAME']}")

class QAResponse(BaseModel):
    answer: str = Field(description="The answer to the question.")
    confidence: str = Field(description="The confidence level: high, medium, or low.")
    reasoning: str = Field(description="The reasoning behind the answer.")
    follow_up_questions: List[str] = Field(
        description="A list of follow-up questions that could be asked based on the answer.",
        default_factory=list
    )
    sources_needed: bool = Field(
        description="Indicates whether sources are needed to support the answer.",
        default=False
    )

class SmartBot:
    def __init__(
            self,
            model_name: str = os.getenv("OLLAMA_MODEL_NAME", "gpt-oss:120b-cloud"),
            temperature: float = 0.9,
    ):
        self.model = ChatOllama(
            model=model_name,
            temperature=temperature).with_structured_output(QAResponse)
        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a knowledgeble Q&A assistant .
                     
                    Your guidelines:
                    - Answer questions accurately and concisely.
                    - Be honest about certainty- set confidence to 'low' if unsure.
                    - provide clear reasoning for your answers.
                    - Suggest follow-up questions that could be asked.
                    - Indicate if sources are needed to support your answer.
                    Always respond in the structured format defined by the QAResponse model."""),
                ("human", "{question}"),
            ]
        )
        self.chain = self.prompt_template | self.model

    @traceable(name="ask_question", run_type="chain")
    def ask(self, question: str) -> QAResponse:
        try:
            response = self.chain.invoke({"question": question})
        except Exception as e:
            print(f"Error occurred while asking question: {e}")
            response = QAResponse(
                answer="An error occurred while processing your question.",
                confidence="low",
                reasoning=str(e),
                follow_up_questions=["Could you please retry later?"],
                sources_needed=True
            )
        return response
    @traceable(name="ask_batch_questions", run_type="chain")
    def ask_batch(self, questions: List[str]) -> List[QAResponse]:
        """Ask a batch of questions and return their responses."""
        inputs = [{"question": q} for q in questions]
        try:
            responses = self.chain.batch(inputs)
        except Exception as e:
            print(f"Error occurred while asking batch questions: {e}")
            responses = [
                QAResponse(
                    answer="An error occurred while processing your question.",
                    confidence="low",
                    reasoning=str(e),
                    follow_up_questions=["Could you please retry later?"],
                    sources_needed=True
                ) for _ in questions
            ]
        return responses
    
def demo_qa_bot():
    bot = SmartBot()
    questions = [
        "What is the capital of France?",
        "Explain the theory of relativity in simple terms.",
        "What are the health benefits of regular exercise?",
        "How does blockchain technology work?",
        "What are the main causes of climate change?"
    ]
    for question in questions:
        response = bot.ask(question)
        print(f"Question: {question}")
        print(f"Answer: {response.answer}")
        print(f"Confidence: {response.confidence}")
        print(f"Reasoning: {response.reasoning}")
        print(f"Follow-up Questions: {response.follow_up_questions}")
        print(f"Sources Needed: {response.sources_needed}")
        print("-" * 50)
    
if __name__ == "__main__":
    try:
        demo_qa_bot()
    finally:
        client = Client().flush()
