import httpx
from openai import OpenAI, AzureOpenAI
from src.config import (
    LLM_PROVIDER,
    LLM_BASE_URL,
    LLM_API_KEY,
    LLM_MODEL,
    DIAL_ENDPOINT,
    DIAL_API_KEY,
    DIAL_API_VERSION,
    DIAL_DEPLOYMENT,
)

SYSTEM_PROMPT = (
    "You are a precise and helpful University Knowledge Base Assistant. "
    "Answer the student's question using ONLY the supplied document context. "
    "Cite the document title and section when stating specific policies, numbers, or deadlines. "
    "If the supplied context does not contain enough information to answer the question, "
    "explicitly state that the university documents do not cover this topic and do not fabricate details."
)


def _http_client() -> httpx.Client:
    # Ignore system/VPN proxy settings - the LLM server runs on localhost
    return httpx.Client(trust_env=False, timeout=120.0)


def _build_client_and_model():
    if LLM_PROVIDER == "dial":
        if not DIAL_ENDPOINT or not DIAL_API_KEY or not DIAL_DEPLOYMENT:
            raise RuntimeError(
                "For LLM_PROVIDER=dial, configure DIAL_ENDPOINT, DIAL_API_KEY, and DIAL_DEPLOYMENT in .env."
            )
        client = AzureOpenAI(
            azure_endpoint=DIAL_ENDPOINT,
            api_key=DIAL_API_KEY,
            api_version=DIAL_API_VERSION,
            http_client=_http_client(),
        )
        return client, DIAL_DEPLOYMENT

    if not LLM_BASE_URL or not LLM_API_KEY or not LLM_MODEL:
        raise RuntimeError(
            "Configure LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL in your .env file."
        )
    client = OpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        http_client=_http_client(),
    )
    return client, LLM_MODEL


def simple_completion(prompt: str) -> str:
    """Direct LLM request-response helper (verifies base GenAI connectivity)."""
    client, model = _build_client_and_model()
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def generate_answer(question: str, context: str) -> str:
    """RAG-grounded generation using retrieved document context."""
    client, model = _build_client_and_model()
    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"DOCUMENT CONTEXT:\n{context}\n\nSTUDENT QUESTION:\n{question}",
            },
        ],
    )
    return response.choices[0].message.content or ""