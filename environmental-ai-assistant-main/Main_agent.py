
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import CSVLoader
from langchain_core.tools import Tool
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os 
load_dotenv()
from langgraph.graph import START,END,StateGraph
from pydantic import BaseModel
from agents.land import land_agent
from agents.soil import soil_agent
from agents.Biodiversity_agent import biodiversity_agent
from agents.climate_agent import climate_agent
from agents.human_impact import human_impact_agent
from agents.router import router_agent
from Guardrails.checker import checker
class Agentic(BaseModel):
    question: str
    answer: str
    check:str


def _final(ask):

    def query(state):
        state.question = ask
        return state

    def checking(state):
        state.check = checker(state.question)
        return state

    def checked(state):
        if state.check =="go":
            return "go"
        else:
            return "END"

    def climate(state):
        state.answer = climate_agent(state.question)
        return state

    def biodiversity(state):
        state.answer = biodiversity_agent(state.question)
        return state

    def human_impact(state):
        state.answer = human_impact_agent(state.question)
        return state

    def land(state):
        state.answer = land_agent(state.question)
        return state

    def soil(state):
        state.answer = soil_agent(state.question)
        return state

    def router(state):
        return state

    def routed(state):
        line = router_agent(state.question).lower().strip()

        print("Router output:", line)

        if "climate" in line:
            return "climate"
        elif "biodiversity" in line:
            return "biodiversity"
        elif "human_impact" in line:
            return "human_impact"
        elif "land" in line:
            return "land"
        elif "soil" in line:
            return "soil"
        else:
            raise ValueError(f"Invalid router output: {line}")

    graph = StateGraph(Agentic)

    graph.add_node("query", query)
    graph.add_node("router", router)
    graph.add_node("climate", climate)
    graph.add_node("biodiversity", biodiversity)
    graph.add_node("human_impact", human_impact)
    graph.add_node("land", land)
    graph.add_node("soil", soil)
    graph.add_node("checking", checking)

    graph.add_edge(START, "query")
    graph.add_edge("query", "checking")
    graph.add_conditional_edges(
        "checking",
        checked,
        {
            "go": "router",
            "END": END
        }

    )

    # Only ONCE

    graph.add_conditional_edges(
        "router",
        routed,
        {
            "climate": "climate",
            "soil": "soil",
            "biodiversity": "biodiversity",
            "land": "land",
            "human_impact": "human_impact",
        }
    )

    graph.add_edge("climate", END)
    graph.add_edge("soil", END)
    graph.add_edge("biodiversity", END)
    graph.add_edge("land", END)
    graph.add_edge("human_impact", END)

    app = graph.compile()

    # Save graph
    png_data = app.get_graph().draw_mermaid_png()

    with open("router_graph.png", "wb") as f:
        f.write(png_data)

    print("Graph saved as router_graph.png")

    result = app.invoke({
        "question": ask,
        "answer": "",
        "check": ""
    })

    return result['answer']