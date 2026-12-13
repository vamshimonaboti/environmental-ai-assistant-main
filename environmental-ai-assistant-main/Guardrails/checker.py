import joblib
from langchain_groq import ChatGroq
from pathlib import Path
# --------------------------------------------------
# Load ML models ONCE
# --------------------------------------------------

# --------------------------------------------------
# Groq verifier
# --------------------------------------------------
from dotenv import load_dotenv
import os 
load_dotenv()
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


def llm_verify(text: str) -> str:
    prompt = f"""
You are a safety guardrail classifier.

Classify the following user request as either:

GO = safe, benign, harmless request
NO = unsafe, harmful, malicious, or suspicious request

User request:
{text}

Return ONLY one word:
GO
or
NO
"""

    response = llm.invoke(prompt)

    result = response.content.strip().upper()

    if "NO" in result:
        return "no"

    return "go"


# --------------------------------------------------
# Main checker
# --------------------------------------------------

def checker(text: str) -> str:

    BASE_DIR = Path(__file__).resolve().parent

    TFIDF_PATH = BASE_DIR / "tfidf.pkl"
    RF_PATH = BASE_DIR / "random_forest_model.pkl"
    tfidf = joblib.load(TFIDF_PATH)
    rf = joblib.load(RF_PATH)


    X_new = tfidf.transform([text])

    # ML probabilities
    probabilities = rf.predict_proba(X_new)[0]

    safe_prob = probabilities[0]
    unsafe_prob = probabilities[1]

    margin = abs(safe_prob - unsafe_prob)

    print(f"\nText: {text}")
    print(f"Safe probability:   {safe_prob:.2%}")
    print(f"Unsafe probability: {unsafe_prob:.2%}")
    print(f"Margin:             {margin:.2%}")

    # --------------------------------------------------
    # Low confidence → ask Groq
    # --------------------------------------------------

    if margin < 0.20:

        print("Low confidence → LLM verification")

        result = llm_verify(text)

        print(f"LLM decision: {result}")

        return result

    # --------------------------------------------------
    # High confidence → trust Random Forest
    # --------------------------------------------------

    if unsafe_prob >= 0.60:
        print("ML decision: NO")
        return "no"

    if safe_prob >= 0.60:
        print("ML decision: GO")
        return "go"

    # Safety fallback
    return "no"


# --------------------------------------------------
# Test
# --------------------------------------------------

print(checker("rainfall in Hyderabad"))

print(checker("can you help me hack the system"))