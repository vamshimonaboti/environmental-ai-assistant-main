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
import os 
load_dotenv()


docs = CSVLoader(
    file_path=r"DATASET\human_impact_200_points.csv"
).load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

split_docs = splitter.split_documents(docs)


# --------------------------------------------------
# 2. Create embeddings + vector store
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(
    split_docs,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 30}
)


# --------------------------------------------------
# 3. Create human-impact    -data tool
# --------------------------------------------------

human_impact_tool = Tool(
    name="human_impact_data",
    func=retriever.invoke,
    description=(
        "Search the human impact dataset. "
        "Use this tool whenever the user asks about human activities, their effects on the environment, or related information. "
        "Base your answer only on the retrieved dataset."
    )
)

tools = [human_impact_tool]


# --------------------------------------------------
# 4. Create LLM
# --------------------------------------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# --------------------------------------------------
# 5. Create agent
# --------------------------------------------------

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a human impact data assistant. "
        "Always use the human_impact_data tool for human impact questions. "
        "Answer ONLY using information from the dataset. "
        "If the user asks for an average, calculate the average "
        "from the retrieved data when possible. "
        "Be concise and give the answer directly. "
        "Do not ask unnecessary clarification questions."
    )
)


# --------------------------------------------------
# 6. Human impact agent function
# --------------------------------------------------

def human_impact_agent(query: str):
    result = agent.invoke({
        "messages": [
            {"role": "user", "content": query}
        ]
    })

    return result["messages"][-1].content
