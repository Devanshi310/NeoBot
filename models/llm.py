"""
models/llm.py
Wrapper around the Groq LLM.  Returns a plain-text response string.
"""

from groq import Groq
from config.config import GROQ_API_KEY, GROQ_MODEL


def get_llm_response(
    messages: list[dict],
    response_mode: str = "detailed",
    temperature: float = 0.3,
) -> str:
    """
    Send a list of chat messages to Groq and return the assistant reply.

    Parameters
    ----------
    messages      : list of {"role": "system"|"user"|"assistant", "content": str}
    response_mode : "concise" | "detailed"  – injected into the system prompt
    temperature   : creativity knob (0 = deterministic, 1 = creative)

    Returns
    -------
    str  – the assistant's reply text, or an error message string
    """
    if not GROQ_API_KEY:
        return "❌ GROQ_API_KEY is not set. Please add it to your environment variables."

    try:
        client = Groq(api_key=GROQ_API_KEY)

        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=1024 if response_mode == "concise" else 3000,
        )

        return completion.choices[0].message.content

    except Exception as e:
        return f"❌ LLM error: {str(e)}"


def build_messages(
    user_query: str,
    context: str,
    chat_history: list[dict],
    response_mode: str,
    web_results: str = "",
) -> list[dict]:
    """
    Assemble the full message list to send to the LLM.

    Includes:
      - system prompt (legal assistant persona + response mode instruction)
      - retrieved RAG context
      - optional live web search results
      - conversation history (last 6 turns to stay within token limits)
      - current user question
    """
    from config.config import CONCISE_INSTRUCTION, DETAILED_INSTRUCTION

    mode_instruction = (
        CONCISE_INSTRUCTION if response_mode == "concise" else DETAILED_INSTRUCTION
    )

    # ── Build context block ───────────────────────────────────────────────────
    context_block = ""
    if context.strip():
        context_block += f"\n\n### Relevant Document Excerpts\n{context}"
    if web_results.strip():
        context_block += f"\n\n### Live Web Search Results\n{web_results}"
    if not context_block.strip():
        context_block = "\n\n(No document context available. Answer from general knowledge.)"

    system_prompt = f"""You are LexBot, an expert AI legal assistant specialising in \
explaining legal documents to non-lawyers in plain English.

Your capabilities:
- Analyse contracts, agreements, policies, and legal filings.
- Identify key clauses, obligations, risks, and rights.
- Summarise complex legal language clearly and accurately.
- Always clarify that you are an AI and cannot provide formal legal advice.

Response style: {mode_instruction}
{context_block}"""

    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    # Keep last 6 turns of history to stay within context window
    for turn in chat_history[-6:]:
        messages.append(turn)

    messages.append({"role": "user", "content": user_query})
    return messages
