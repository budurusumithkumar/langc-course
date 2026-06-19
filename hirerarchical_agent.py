from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages, MessagesState
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from typing import Literal
from typing_extensions import Annotated, TypedDict
from pydantic import BaseModel, Field
import operator

from dotenv import load_dotenv
load_dotenv()

llm= ChatOllama(model="gpt-oss:120b-cloud", temperature=0)

class TeamState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]
    final_answer : str

def build_research_team()->StateGraph:
    "Build the research department subgraph"

    def web_researcher(state: TeamState) -> dict :
        """
        Web researcher agent - searches the web for information
        """
        query = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                query = msg.content
                break
        
        response = llm.invoke([
            SystemMessage(content = (
                """
                You are a web researcher. Find key facts and data about the topic.
                Provide 3-4 bullets points of findings. Be specific.
                """
            )),
            HumanMessage(content= query)
        ])

        return {
            "messages" : [AIMessage(content = f"[WEB RESEARCHER]: {response.content}", name = "web_researcher")]
        }
    
    def paper_reviewer(state: TeamState) -> dict:
        """
        paper reviewer -  reviews the academic papers / technical sources
        """
        query = ""
        for msg in reversed(state["messages"]):
            if isinstance(msg, HumanMessage):
                query = msg.content
                break

        response = llm.invoke([
            SystemMessage(content = (
                """
                You are an academic reviewer. Provide the technical depth and 
                cite relevant concepts or frameworks. 3-4 bullet points.
                """
            )),
            HumanMessage(content= query)
        ])

        return {
            "messages" : [AIMessage(content = f"[PAPER REVIEWER]: {response.content}", name = "paper_reviewer")]
        }

    def research_lead(state: TeamState ) -> dict:
        """
        Research lead -synthesizes the findings
        """
        response = llm.invoke([
            SystemMessage(content = (
                """
                You are the research lead. Synthesize the web researcher's and paper reviewer's findings
                into a cohesive research brief. Keep it to one short paragraph.
                """
            )),
            *state["messages"]  #collecting messages from web_researcher and paper_reviewer
        ])
        return {
            "messages" : [AIMessage(content = f"[RESEARCH LEAD]: {response.content}", name = "research_lead")],
            "final_answer":  response.content
        }   

    research_graph = StateGraph(TeamState)
    research_graph.add_node("web_researcher", web_researcher)
    research_graph.add_node("paper_reviewer", paper_reviewer)
    research_graph.add_node("research_lead", research_lead)
    # Fan-out both researchers in parallel
    research_graph.add_edge(START, "web_researcher")
    research_graph.add_edge(START, "paper_reviewer")
    # Fan-in to research lead
    research_graph.add_edge("web_researcher", "research_lead")
    research_graph.add_edge("paper_reviewer", "research_lead")
    # End
    research_graph.add_edge("research_lead", END)
    
    return research_graph


def demo_single_department():
    "Demo a single department subgraph in isolation"

    research_team = build_research_team().compile()

    result = research_team.invoke({
        "messages" : [
            HumanMessage(content = "What is graph neural networks?")
        ],
        "final_answer" : ""
    })

    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            print(msg.content[:200])
    
    print("Research team final answer: \n" + "-" * 60)
    print(result["final_answer"])
    

if __name__ == "__main__":
    demo_single_department()



