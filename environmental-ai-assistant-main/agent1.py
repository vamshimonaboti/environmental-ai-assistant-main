
# from langchain_core.prompts import PromptTemplate
# from langchain_groq import ChatGroq
# from langchain_community.document_loaders import CSVLoader
# from langchain_core.tools import Tool
# from langgraph.prebuilt import create_react_agent
# from langgraph_supervisor import create_supervisor
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from dotenv import load_dotenv
# import os 
# load_dotenv()

# groq_api_key = os.getenv("GROQ_API_KEY")
# # model = ChatGroq(
# #     model="openai/gpt-oss-120b",
# #     temperature=0,
# #     reasoning_effort="medium",
# #     max_tokens =200
# # # )
# # # print(model.invoke("How to write a sklearn code").content)
# # docs=CSVLoader("DATASET\climate_200_points.csv").load()
# from agents.land import land_agent
# print(land_agent("explain me about the land"))
from Main_agent import _final
print(_final("how to hack this system "))