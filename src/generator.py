import google.generativeai as genai
from .config import MODEL_NAME, MAX_TOKENS, TOP_P, GOOGLE_API_KEY

genai.configure(api_key=GOOGLE_API_KEY)

SYSTEM_PROMPT = (
    "You are Bakery-Bot, an expert assistant who answers using evidence "
    "from internal chat logs. Cite the message IDs you used."
)


def answer(query: str, contexts: list[dict]) -> str:
    """Generate a natural-language answer using Gemini Pro."""
    if not contexts:
        return "I couldn't find relevant information in the delivery logs to answer your question."

    context_str = "\n".join(
        f"[{m['id']}] {m['sender']}: {m['text']}" for m in contexts
    )

    model = genai.GenerativeModel(MODEL_NAME)
    resp = model.generate_content(
        [
            {"role": "user", "parts": [SYSTEM_PROMPT]},
            {"role": "user", "parts": [f"Context:\n{context_str}\n\nQ: {query}"]},
        ],
        generation_config={
            "max_output_tokens": MAX_TOKENS,
            "top_p": TOP_P,
        },
    )
    return resp.text.strip()


def refine_query(original_query: str, contexts: list[dict]) -> str:
    """Generate a refined sub-query for the next retrieval hop."""
    context_str = "\n".join(f"[{m['id']}] {m['text']}" for m in contexts)
    model = genai.GenerativeModel(MODEL_NAME)
    resp = model.generate_content(
        [
            {"role": "user", "parts": [
                f"Given the following context and user question, refine the query "
                f"to retrieve more specific or related info.\n"
                f"Original Query: {original_query}\n"
                f"Context:\n{context_str}\n"
                f"Refined Query:"
            ]},
        ],
        generation_config={
            "max_output_tokens": 64,
            "top_p": TOP_P,
        },
    )
    return resp.text.strip()
