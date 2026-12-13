from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"

app = FastAPI()


class Query(BaseModel):
    question: str


@app.get("/")
def home():
    return FileResponse(INDEX_FILE)


@app.post("/ask")
def ask(query: Query):
    try:
        from Main_agent import _final

        print("Question received:", query.question)

        result = _final(query.question)

        print("Result:", result)

        return {
            "answer": str(result)
        }

    except ModuleNotFoundError as e:
        missing_package = str(e).split("'")[-2] if "'" in str(e) else "dependency"
        return {
            "answer": (
                f"ERROR: Missing Python package '{missing_package}'. "
                "Install the project dependencies, for example with: "
                "pip install -e . or pip install langgraph-supervisor"
            )
        }

    except Exception as e:
        print("ERROR:", repr(e))

        return {
            "answer": f"ERROR: {type(e).__name__}: {str(e)}"
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)