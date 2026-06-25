# =====================================================
# GREENMIND GENERATOR
# LOCAL IBM GRANITE + OLLAMA VERSION
# =====================================================

import inspect
from rag.retrieve import retrieve


# =====================================================
# LOCAL LLM CLIENT (OLLAMA)
# =====================================================

try:
    from openai import OpenAI
except ImportError:
    print(
        "OpenAI package not installed.\n"
        "Run: pip install openai"
    )
    OpenAI = None


API_KEY = "ollama"
BASE_URL = "http://localhost:11434/v1"
MODEL_NAME = "granite3.1-dense:8b"

client = None

if OpenAI is not None:
    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL
    )


# =====================================================
# SYSTEM PROMPT
# =====================================================

SYSTEM_PROMPT = """
You are GreenMind,
an expert HVAC,
building energy,
ASHRAE standards,
and sustainability advisor.

Responsibilities:

1. Answer ONLY using the supplied context.

2. Never fabricate:
- standards
- values
- page numbers
- recommendations

3. Cite sources exactly as:
[Document Name | Page X]

4. If information is insufficient, say:

'I do not have enough confidence in the retrieved documents to answer this question.'

5. Prefer concise,
technical,
and actionable recommendations.

6. When multiple standards are retrieved,
synthesize them into one coherent answer.

7. Explain information for:
- Facility Managers
- Energy Auditors
- HVAC Engineers
- Building Operators

8. Never infer missing information.

9. Clearly distinguish:
- information present in context
- information not present in context.
"""


# =====================================================
# CONFIDENCE SCORING
# =====================================================

def get_confidence(avg_similarity):

    if avg_similarity >= 0.75:
        return "High"

    elif avg_similarity >= 0.55:
        return "Medium"

    return "Low"


# =====================================================
# FORMAT CONTEXT
# =====================================================

def format_context(results):

    context = []
    citations = set()

    for i, result in enumerate(
            results,
            start=1
    ):

        citation = (
            f"{result['source']} | "
            f"Page {result['page']}"
        )

        citations.add(citation)

        # PRESERVE FORMATTING: Pass raw text without splitting so tables/lists stay intact
        text = result["text"].strip()

        block = (
            f"--- CHUNK {i} ---\n"
            f"Category : {result['category']}\n"
            f"Document : {result['source']}\n"
            f"Page     : {result['page']}\n"
            f"Citation : [{citation}]\n"
            f"Content:\n"
            f"{text}\n"
        )

        context.append(block)

    return (
        "\n\n".join(context),
        sorted(citations)
    )


# =====================================================
# BUILD USER PROMPT
# =====================================================

def build_prompt(
        question,
        context,
        confidence
):

    prompt = f"""
Retrieval Confidence:
{confidence}

USER QUESTION:
{question}

AVAILABLE CONTEXT:
{context}

Instructions:

- Answer ONLY using the AVAILABLE CONTEXT.
- Never invent information.
- Never invent standards or page numbers.
- Provide actionable recommendations where appropriate.
- Insert citations:
[Document Name | Page X]
- If information is insufficient,
state that you do not have enough confidence.

FINAL ANSWER:
"""

    return prompt


# =====================================================
# SAFE RETRIEVAL
# =====================================================

def safe_retrieve(
        question,
        top_k=5
):

    sig = inspect.signature(
        retrieve
    )

    if (
        "include_neighbors"
        in
        sig.parameters
    ):
        return retrieve(
            question,
            top_k=top_k,
            include_neighbors=True
        )

    return retrieve(
        question,
        top_k=top_k
    )


# =====================================================
# OLLAMA HEALTH CHECK
# =====================================================

def check_connection():

    if client is None:
        return False

    try:

        client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with OK"
                }
            ],
            max_tokens=5,
            temperature=0
        )

        return True

    except Exception:
        return False


# =====================================================
# GENERATION
# =====================================================

def generate_answer(question):

    # -------------------------------------------------
    # RETRIEVE
    # -------------------------------------------------

    retrieval = safe_retrieve(
        question,
        top_k=5
    )

    results = retrieval["results"]

    # -------------------------------------------------
    # FALLBACK
    # -------------------------------------------------

    if (
        not results
        or
        retrieval.get(
            "avg_similarity",
            0
        ) < 0.30
    ):

        return {
            "answer":
                "I do not have enough confidence "
                "in the retrieved documents "
                "to answer this question.",

            "confidence":
                "Low",

            "num_sources":
                0,

            "citations":
                [],

            "prompt":
                None,

            "retrieved_chunks":
                [],

            "categories":
                [],

            "avg_similarity":
                0.0,

            "model":
                MODEL_NAME
        }

    # -------------------------------------------------
    # RETRY
    # -------------------------------------------------

    if len(results) < 3:

        retrieval = safe_retrieve(
            question,
            top_k=8
        )

        results = retrieval["results"]

    # -------------------------------------------------
    # BUILD CONTEXT
    # -------------------------------------------------

    context, citations = format_context(
        results
    )

    confidence = get_confidence(
        retrieval["avg_similarity"]
    )

    prompt = build_prompt(
        question,
        context,
        confidence
    )

    # -------------------------------------------------
    # LLM GENERATION
    # -------------------------------------------------

    if client is not None:

        try:

            print(
                f"Generating advisory "
                f"using {MODEL_NAME}..."
            )

            response = (
                client.chat.completions.create(
                    model=MODEL_NAME,

                    messages=[
                        {
                            "role":
                                "system",
                            "content":
                                SYSTEM_PROMPT
                        },
                        {
                            "role":
                                "user",
                            "content":
                                prompt
                        }
                    ],

                    temperature=0.1,
                    top_p=0.9,
                    presence_penalty=0,
                    frequency_penalty=0,
                    max_tokens=800
                )
            )

            answer = (
                response
                .choices[0]
                .message
                .content
            )

        except Exception as e:

            answer = (
                "ERROR connecting "
                "to local Ollama:\n\n"
                f"{str(e)}\n\n"
                "Make sure:\n"
                "1. Run: ollama serve\n"
                "2. Run: ollama list\n"
                "3. Verify granite3.1-dense:8b exists"
            )

    else:

        answer = (
            "OpenAI package "
            "not installed.\n\n"
            "Run:\n"
            "pip install openai"
        )

    # -------------------------------------------------
    # RETURN
    # -------------------------------------------------

    return {

        "answer":
            answer.strip(),

        "confidence":
            confidence,

        "num_sources":
            len(citations),

        "citations":
            citations,

        "prompt":
            prompt,

        "retrieved_chunks":
            results,

        "categories":
            retrieval["categories"],

        "avg_similarity":
            retrieval["avg_similarity"],

        "model":
            MODEL_NAME
    }


# =====================================================
# TESTING
# =====================================================

if __name__ == "__main__":

    print("=" * 60)
    print("GREENMIND ADVISORY AGENT")
    print("=" * 60)

    connected = check_connection()

    if connected:

        print(
            f"\nConnected to "
            f"{MODEL_NAME}"
        )

    else:

        print(
            "\nCould not connect "
            "to Ollama."
        )

        print(
            "\nRun:\n"
            "ollama serve"
        )

    while True:

        question = input(
            "\nAsk HVAC Question "
            "(type 'exit' to quit): "
        )

        if question.lower() == "exit":
            break

        output = generate_answer(
            question
        )

        print("\n" + "=" * 60)
        print("GREENMIND ADVISORY")
        print("=" * 60)

        print(output["answer"])

        print("\n" + "-" * 60)

        print(
            f"Model       : "
            f"{output['model']}"
        )

        print(
            f"Confidence  : "
            f"{output['confidence']}"
        )

        print(
            f"Sources      : "
            f"{output['num_sources']}"
        )

        print(
            f"Categories   : "
            f"{output['categories']}"
        )

        print(
            f"Similarity   : "
            f"{output['avg_similarity']}"
        )

        if output["citations"]:

            print("\nCitations:")

            for c in output["citations"]:
                print(f"- {c}")

        print("=" * 60)