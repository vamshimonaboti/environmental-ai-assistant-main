from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import CSVLoader
from langchain_core.tools import Tool
from langchain.agents import create_agent
from langgraph_supervisor import create_supervisor
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
import os 
load_dotenv()


prompt=PromptTemplate.from_template(""""
You are the supervisor/router for an environmental data assistant.

Your job is to understand the user's question and route it to the most appropriate specialist agent.

Available agents:

1. climate_agent
   - Temperature
   - Rainfall
   - Humidity
   - Climate conditions
   - Weather/climate statistics

2. soil_agent
   - Soil type
   - Soil quality
   - Soil properties
   - Soil nutrients
   - Soil-related information

3. land_agent
   - Land use
   - Land cover
   - Land changes
   - Deforestation
   - Agriculture/urban land information

4. biodiversity_agent
   - Biodiversity
   - Species
   - Wildlife
   - Ecosystems
   - Species diversity
   - Conservation

5. human_impact_agent
   - Pollution
   - Human activities
   - Environmental damage
   - Carbon emissions
   - Human impact on the environment

Routing rules:
- Choose the agent that is most relevant to the user's question.
- If a question involves multiple topics, choose the agent that can best answer the main question.
- Do not answer the user's question yourself.
- Route the request to exactly one specialist agent.
- Keep the routing decision simple and deterministic.

Examples:

"What is the average temperature?"
-> climate_agent

"What is the rainfall in this dataset?"
-> climate_agent

"What type of soil is present?"
-> soil_agent

"How much agricultural land is there?"
-> land_agent

"What species are found in the region?"
-> biodiversity_agent

"How does pollution affect the environment?"
-> human_impact_agent{query}

""")
llm=ChatGroq(
    model="openai/gpt-oss-120b")
chain1=prompt | llm|StrOutputParser()
def router_agent(query: str):
    result = chain1.invoke({
        "query": query
    })
    return result

print(router_agent("What is the average temperature?"))