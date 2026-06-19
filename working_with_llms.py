
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

def demo_init_chat_model():
    model = init_chat_model(
        "gpt-oss:120b-cloud",
        temperature=0.9, 
        model_provider="ollama",
        max_tokens=500,
        max_retries=3,
        streaming=True)
    response = model.invoke("What is the capital of France? Answer in one word.")
    print(response.content)
    
if __name__ == "__main__":
    demo_init_chat_model()