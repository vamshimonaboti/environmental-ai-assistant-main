# 🌍 Environmental AI Assistant

> **An agentic AI system for intelligent environmental data analysis using LangGraph, LangChain, RAG, and specialized environmental agents.**

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat\&logo=python\&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat\&logo=fastapi\&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-1C3C3C?style=flat)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-1C3C3C?style=flat)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-LLM-orange?style=flat)](https://groq.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

## 📌 Overview

**Environmental AI Assistant** is an AI-powered environmental question-answering system designed to analyze environmental information across multiple specialized domains.

Instead of sending every question directly to a single LLM, the system uses an **agentic routing architecture**. A guardrail first evaluates the user's request, after which a router determines which environmental specialist is best suited to answer the question.

The system currently supports five specialized areas:

* 🌦️ **Climate**
* 🌱 **Soil**
* 🗺️ **Land**
* 🐾 **Biodiversity**
* 🏭 **Human Impact**

Each specialist agent retrieves relevant information from its corresponding environmental dataset using **FAISS vector search** and **Hugging Face sentence embeddings**, then uses an LLM to formulate the final response.

---

## ✨ Key Features

### 🤖 Multi-Agent Architecture

The application contains specialized agents for different environmental domains:

| Agent                 | Handles                                                                |
| --------------------- | ---------------------------------------------------------------------- |
| 🌦️ Climate Agent     | Temperature, rainfall, humidity, climate and weather-related data      |
| 🌱 Soil Agent         | Soil properties, soil quality and soil-related information             |
| 🗺️ Land Agent        | Land use, land cover and land changes                                  |
| 🐾 Biodiversity Agent | Species, ecosystems, wildlife and biodiversity                         |
| 🏭 Human Impact Agent | Pollution, human activities, environmental damage and carbon emissions |

The router analyzes the question and directs it to **one relevant specialist agent**.

### 🔎 Retrieval-Augmented Generation

Each specialist works with its own environmental dataset.

The data is:

1. Loaded from CSV files
2. Split into smaller text chunks
3. Converted into vector embeddings
4. Stored in a FAISS vector store
5. Retrieved using semantic similarity
6. Passed to the specialist agent for answering

The project uses the `sentence-transformers/all-MiniLM-L6-v2` embedding model.

### 🛡️ Safety Guardrails

Before an environmental question reaches the specialist agents, it passes through a safety layer.

The guardrail combines:

* TF-IDF feature extraction
* Random Forest classification
* Confidence-based decision making
* Groq LLM verification for uncertain requests

High-confidence unsafe requests are rejected, while low-confidence cases are sent to the LLM verifier for additional evaluation.

### ⚡ Fast API Backend

The project provides a lightweight FastAPI application with:

* `GET /` — Serves the web interface
* `POST /ask` — Accepts an environmental question and returns the AI-generated answer

The API runs locally on port `8000` by default.

---

## 🧠 System Architecture

```text
                    ┌──────────────────────┐
                    │       User Query     │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Safety Guardrail   │
                    │                      │
                    │ TF-IDF + Random      │
                    │ Forest + LLM Check   │
                    └──────────┬───────────┘
                               │
                         Safe Request
                               │
                               ▼
                    ┌──────────────────────┐
                    │    Router Agent      │
                    │                      │
                    │   Groq LLM + Prompt  │
                    └──────────┬───────────┘
                               │
          ┌────────┬───────────┼───────────┬────────────┐
          ▼        ▼           ▼           ▼            ▼
       Climate    Soil        Land    Biodiversity   Human
       Agent     Agent       Agent       Agent       Impact
          │        │           │           │            │
          ▼        ▼           ▼           ▼            ▼
       Climate   Soil        Land     Biodiversity   Human Impact
       Dataset  Dataset     Dataset      Dataset       Dataset
          │        │           │           │            │
          └────────┴───────────┼───────────┴────────────┘
                               │
                               ▼
                         FAISS Retrieval
                               │
                               ▼
                      Hugging Face Embeddings
                               │
                               ▼
                         Groq LLM Agent
                               │
                               ▼
                       Final Answer
```

The routing workflow is implemented as a LangGraph `StateGraph`, with conditional edges connecting the safety checker, router, and specialist agents.

---

## 📂 Project Structure

```text
environmental-ai-assistant/
│
├── 📁 DATASET/
│   ├── climate_200_points.csv
│   ├── soil_200_points.csv
│   ├── land_200_points.csv
│   ├── biodiversity_200_points.csv
│   └── human_impact_200_points.csv
│
├── 📁 Guardrails/
│   ├── checker.py
│   ├── tfidf.pkl
│   └── random_forest_model.pkl
│
├── 📁 agents/
│   ├── climate_agent.py
│   ├── soil.py
│   ├── land.py
│   ├── Biodiversity_agent.py
│   ├── human_impact.py
│   └── router.py
│
├── Main_agent.py
├── agent1.py
├── app.py
├── index.html
├── Dockerfile
├── pyproject.toml
├── uv.lock
├── router_graph.png
├── .python-version
└── README.md
```

---

## 🔄 How It Works

### 1. User submits a question

For example:

```text
"What is the average rainfall?"
```

### 2. Safety verification

The request is evaluated by the guardrail system.

The guardrail uses the trained Random Forest model to estimate whether the request is safe. If the model is uncertain, the request is additionally verified using an LLM.

### 3. Intelligent routing

The router determines which specialist should handle the question.

For example:

```text
"What is the average rainfall?"
            ↓
      Climate Agent
```

The router supports climate, soil, land, biodiversity, and human-impact categories.

### 4. Dataset retrieval

The selected specialist searches its domain-specific dataset using FAISS semantic similarity search.

For example, the climate agent searches:

```text
DATASET/climate_200_points.csv
```

and retrieves the most relevant information.

### 5. AI-generated answer

The retrieved information is passed to the specialist agent, which uses the Groq-hosted LLM to generate a concise answer based on the available dataset.

---

## 🛠️ Technology Stack

| Technology                | Purpose                       |
| ------------------------- | ----------------------------- |
| **Python 3.12+**          | Core programming language     |
| **FastAPI**               | Backend API                   |
| **LangChain**             | LLM and retrieval framework   |
| **LangGraph**             | Agent workflow and routing    |
| **LangGraph Supervisor**  | Agent orchestration           |
| **Groq**                  | LLM inference                 |
| **FAISS**                 | Vector similarity search      |
| **Hugging Face**          | Text embeddings               |
| **Sentence Transformers** | `all-MiniLM-L6-v2` embeddings |
| **Pandas**                | Data processing               |
| **Joblib**                | Loading ML guardrail models   |
| **Uvicorn**               | ASGI server                   |

The project's declared dependencies are maintained in `pyproject.toml`.

---

## 🚀 Getting Started

### Prerequisites

Make sure you have:

* Python **3.12 or newer**
* A **Groq API key**
* Git
* Internet access for downloading the required embedding model

### 1. Clone the repository

```bash
git clone https://github.com/adil-998/environmental-ai-assistant.git

cd environmental-ai-assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

Using pip:

```bash
pip install -e .
```

Or install the dependencies listed in the project configuration:

```bash
pip install -r requirements.txt
```

> If a `requirements.txt` file is not present in your checkout, use `pip install -e .`.

### 4. Configure your API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The application loads environment variables using `python-dotenv`.

### 5. Start the application

```bash
python app.py
```

The FastAPI server will start at:

```text
http://127.0.0.1:8000
```

Open the address in your browser to access the application.

---

## 🔌 API Usage

### Ask a Question

**Endpoint**

```http
POST /ask
```

**Request**

```json
{
  "question": "What is the average rainfall?"
}
```

**Response**

```json
{
  "answer": "..."
}
```

The `/ask` endpoint accepts a question, passes it through the agentic workflow, and returns the generated answer.

### Example with cURL

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
     -H "Content-Type: application/json" \
     -d "{\"question\":\"What is the average rainfall?\"}"
```

---

## 💬 Example Questions

### 🌦️ Climate

```text
What is the average temperature?
```

```text
What is the rainfall in the dataset?
```

```text
What is the average humidity?
```

### 🌱 Soil

```text
What type of soil is present?
```

```text
What are the soil properties?
```

### 🗺️ Land

```text
How much agricultural land is present?
```

```text
What changes are present in land use?
```

### 🐾 Biodiversity

```text
What species are found in the region?
```

```text
What does the dataset say about biodiversity?
```

### 🏭 Human Impact

```text
How does pollution affect the environment?
```

```text
What human activities are affecting the environment?
```

---

## 📊 Data Sources

The project currently works with five domain-specific CSV datasets:

```text
DATASET/
├── climate_200_points.csv
├── soil_200_points.csv
├── land_200_points.csv
├── biodiversity_200_points.csv
└── human_impact_200_points.csv
```

Each dataset is processed independently by its corresponding specialist agent.

This separation makes the system easier to extend with additional environmental domains in the future.

---

## 🛡️ Guardrail Architecture

Safety is handled before the question reaches the environmental agents.

```text
User Query
    │
    ▼
TF-IDF Vectorization
    │
    ▼
Random Forest Classifier
    │
    ├── High confidence → Safe / Unsafe
    │
    └── Low confidence
             │
             ▼
        Groq LLM Check
             │
             ▼
        Final Decision
```

The guardrail uses a confidence margin to decide when additional LLM verification is necessary. Unsafe requests are stopped before reaching the specialist-agent workflow.

---

## 🧩 Why a Multi-Agent Approach?

A single general-purpose LLM can answer many questions, but environmental analysis often benefits from **domain separation**.

This project separates environmental knowledge into specialized agents so that:

* Each agent focuses on one environmental domain.
* Retrieval is performed against the relevant dataset.
* The router determines the most appropriate specialist.
* Dataset-grounded instructions reduce irrelevant responses.
* New environmental domains can be added as independent agents.

This architecture also provides a foundation for expanding the system into a larger environmental intelligence platform.

---

## 📈 Future Improvements

Potential improvements include:

* [ ] Add more environmental datasets
* [ ] Support multi-agent answers for questions spanning multiple domains
* [ ] Add conversation memory
* [ ] Improve citation and source attribution
* [ ] Add richer data visualizations
* [ ] Add automated evaluation and benchmarking
* [ ] Improve guardrail model evaluation
* [ ] Add authentication and rate limiting
* [ ] Add production deployment configuration
* [ ] Add automated tests
* [ ] Improve error handling and logging
* [ ] Add Docker-based deployment
* [ ] Add real-time environmental data sources

---

## 🐳 Docker

A `Dockerfile` is included in the repository for containerized deployment.

Build the image:

```bash
docker build -t environmental-ai-assistant .
```

Run the container:

```bash
docker run -p 8000:8000 --env-file .env environmental-ai-assistant
```

Then open:

```text
http://localhost:8000
```

> Make sure your container configuration exposes the same port used by the application.

---

## 🔐 Security Notes

Never commit API keys or other secrets to GitHub.

Use environment variables:

```env
GROQ_API_KEY=your_api_key
```

and keep `.env` out of version control:

```gitignore
.env
```

If an API key has accidentally been committed, revoke it and generate a new one immediately.

---

## 🤝 Contributing

Contributions and improvements are welcome.

A typical workflow:

```bash
# Fork the repository

git clone https://github.com/adil-998/environmental-ai-assistant.git

# Create a feature branch
git checkout -b feature/my-feature

# Make your changes

# Commit
git add .
git commit -m "Add new environmental feature"

# Push
git push origin feature/my-feature
```

Then open a pull request.

---

## 📄 License

This project is currently available under the **MIT License**.

---

## 👨‍💻 Author

**Adil**

GitHub:
https://github.com/adil-998

Project:
https://github.com/adil-998/environmental-ai-assistant

---

## ⭐ Acknowledgements

This project was built using open-source technologies including:

* LangChain
* LangGraph
* FastAPI
* FAISS
* Hugging Face Sentence Transformers
* Groq
* Python

---

## 🌱 Project Vision

The goal of **Environmental AI Assistant** is to explore how modern **agentic AI, retrieval-augmented generation, vector search, and safety guardrails** can be combined to build reliable tools for environmental data analysis.

> **Ask an environmental question.
> Let the system find the right specialist.
> Retrieve the relevant data.
> Get an AI-powered answer. 🌍🤖**
