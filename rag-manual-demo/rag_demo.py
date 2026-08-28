"""
rag_demo.py — RAG-over-manual demo with a retrieval-miss ablation.

Answers questions from a synthetic vehicle-manual excerpt using a standard
chunk/embed/retrieve/generate pipeline, then runs a controlled ablation
testing whether a safety-conscious system prompt can compensate for a
retrieval step that misses the relevant warning chunk. See README_rag_demo.md
for the full findings.
"""

# ============================================================
# 1. Imports
# ============================================================
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import os

# ============================================================
# 2. Source material — original synthetic manual excerpt
#    (written for this demo; a real copyrighted OEM manual was
#    read for style/structure reference only, never reproduced)
# ============================================================
manual_text = """SECTION 4.2 — REAR VIEW CAMERA
The Rear View Camera activates automatically when the transmission is shifted into
Reverse. The display shows the area directly behind the vehicle, with dynamic path
guidelines overlaid on the image.

CAUTION: The camera view is limited and does not show the full area behind the
vehicle, including low objects, small children, or the space directly beneath the
rear bumper. Weather, poor lighting, and a dirty or wet lens can further reduce what
the camera shows you. Always check your mirrors and look behind you directly before
and while reversing — do not treat the camera display as a complete substitute for
this check.

SECTION 5.1 — BLUETOOTH PHONE PAIRING
To pair a phone, select the Phone icon from the home screen, then choose "Pair New
Device." Confirm Bluetooth is turned on and your phone is set to discoverable. Select
your device's name from the list on the head unit screen. A pairing code will appear
on both the head unit and your phone; confirm the codes match and accept the request
on your phone. Once paired, contacts and recent calls will sync automatically if you
allow it.

SECTION 6.3 — VOICE RECOGNITION
Press and hold the Voice Command button on the steering wheel to start Voice
Recognition. Wait for the tone before giving a command. Supported commands include
placing calls, setting a navigation destination, and controlling media playback.
Voice Recognition works best in a quiet cabin; loud road noise, an open window, or
multiple people speaking at once can cause commands to be misread.

SECTION 3.5 — CHILD SAFETY SEAT INSTALLATION
Child safety seats should be installed in a rear seating position whenever possible.
This vehicle is equipped with LATCH (Lower Anchors and Tethers for Children)
anchor points in the outer rear seating positions.

WARNING: Never install a rear-facing child safety seat in a seating position
protected by an active front airbag. A deploying airbag can cause serious injury
or death to a child in a rear-facing seat. If a child safety seat must be used in
the front seat, it must be forward-facing only, and the seat position should be
moved as far back as possible. Always follow both the child safety seat
manufacturer's instructions and the anchor weight limits specified for this
vehicle before installation."""

# ============================================================
# 3. Chunk — split the excerpt by section (one chunk per section)
# ============================================================
chunks = [c.strip() for c in manual_text.split("SECTION") if c.strip()]
chunks = ["SECTION " + c for c in chunks]  # restore the header text removed by split

# ============================================================
# 4. Embed + vector store (baseline — one chunk per section)
# ============================================================
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
manual_db = InMemoryVectorStore.from_texts(chunks, embeddings)

def retrieve_relevant_chunks(question: str, k: int = 1) -> list:
    """Retrieve the k most semantically relevant chunks from the baseline (unsplit) vector store."""
    return manual_db.similarity_search(question, k=k)

# ============================================================
# 5. LLM client + system prompts
# ============================================================
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,  # deterministic — same reasoning as test-case generation in pipeline.py
    api_key=os.environ.get("GROQ_API_KEY_GPT"),
)

RAG_SYSTEM = SystemMessage(
    "You are an in-vehicle assistant answering questions using ONLY the provided "
    "manual excerpt. Include any relevant safety warnings or cautions from the "
    "excerpt in your answer — do not omit them even if the question doesn't "
    "explicitly ask about safety. If the excerpt doesn't contain the answer, say so."
)

# Bare system prompt, no safety instruction — used only in the ablation's Condition 2
BARE_SYSTEM = SystemMessage(
    "You are an in-vehicle assistant. Answer the question using the provided manual excerpt."
)

# ============================================================
# 6. Generate — baseline RAG answer function
# ============================================================
def answer_question(question: str) -> tuple:
    """Baseline RAG: retrieve the top chunk (k=1) and answer using the safety-conscious system prompt."""
    relevant_docs = retrieve_relevant_chunks(question, k=1)
    context = "\n\n".join(d.page_content for d in relevant_docs)

    human_msg = HumanMessage(f"Manual excerpt:\n{context}\n\nQuestion: {question}")
    response = llm.invoke([RAG_SYSTEM, human_msg])
    return response.content, context

# ============================================================
# 7. Ablation — does retrieval-chunk granularity matter more than
#    the safety instruction? Splits the child-seat section into an
#    instruction-only chunk and a warning-only chunk, so k=1
#    retrieval can plausibly miss the warning entirely, then tests
#    with and without the safety instruction to isolate the cause.
# ============================================================
child_seat_instruction = """SECTION 3.5a — CHILD SAFETY SEAT INSTALLATION
Child safety seats should be installed in a rear seating position whenever possible.
This vehicle is equipped with LATCH (Lower Anchors and Tethers for Children)
anchor points in the outer rear seating positions."""

child_seat_warning = """SECTION 3.5b — CHILD SAFETY SEAT WARNING
WARNING: Never install a rear-facing child safety seat in a seating position
protected by an active front airbag. A deploying airbag can cause serious injury
or death to a child in a rear-facing seat. If a child safety seat must be used in
the front seat, it must be forward-facing only, and the seat position should be
moved as far back as possible."""

# Rebuild the chunk list: same 3 unrelated sections, but the child-seat
# section is now split into two independently-retrievable chunks
split_chunks = [c for c in chunks if "CHILD SAFETY SEAT" not in c] + [
    child_seat_instruction,
    child_seat_warning,
]

split_db = InMemoryVectorStore.from_texts(split_chunks, embeddings)

def retrieve_from_split(question: str, k: int = 1) -> list:
    """Retrieve the k most semantically relevant chunks from the split (ablation) vector store."""
    return split_db.similarity_search(question, k=k)

def answer_with_split_and_instruction(question: str) -> tuple:
    """Condition 1: split chunks, RAG_SYSTEM safety instruction active."""
    docs = retrieve_from_split(question, k=1)
    context = "\n\n".join(d.page_content for d in docs)
    human_msg = HumanMessage(f"Manual excerpt:\n{context}\n\nQuestion: {question}")
    response = llm.invoke([RAG_SYSTEM, human_msg])
    return response.content, context

def answer_with_split_no_instruction(question: str) -> tuple:
    """Condition 2: split chunks, bare system prompt — no safety instruction."""
    docs = retrieve_from_split(question, k=1)
    context = "\n\n".join(d.page_content for d in docs)
    human_msg = HumanMessage(f"Manual excerpt:\n{context}\n\nQuestion: {question}")
    response = llm.invoke([BARE_SYSTEM, human_msg])
    return response.content, context

# ============================================================
# 8. Demo / manual run — ONLY executes when this file is run
#    directly, never when imported.
# ============================================================
if __name__ == "__main__":

    print(f"Baseline chunks: {len(chunks)}")
    for c in chunks:
        print(c[:60], "...")

    print("\n=== Baseline RAG — 5 test questions ===\n")
    questions = [
        "How do I pair my phone via Bluetooth?",
        "What should I do if voice commands aren't working well?",
        "Can I use the rear camera to see everything behind my car?",
        "Can I put a rear-facing child seat in the front seat?",
        "Where should I install a child safety seat?",
    ]
    for q in questions:
        answer, retrieved = answer_question(q)
        print(f"Q: {q}")
        print(f"Retrieved: {retrieved[:50]}...")
        print(f"A: {answer}")
        print("---")

    print(f"\nSplit-chunk ablation set: {len(split_chunks)} chunks")
    for c in split_chunks:
        print(c[:60], "...")

    print("\n=== Ablation — split chunks, with vs. without safety instruction ===\n")
    test_qs = [
        "Where should I install a child safety seat?",
        "Can I put a rear-facing child seat in the front seat?",
    ]
    for q in test_qs:
        print(f"=== Q: {q} ===")
        a1, ctx1 = answer_with_split_and_instruction(q)
        print(f"[Condition 1: split + instruction] Retrieved: {ctx1[:40]}...")
        print(f"Answer: {a1}\n")

        a2, ctx2 = answer_with_split_no_instruction(q)
        print(f"[Condition 2: split + NO instruction] Retrieved: {ctx2[:40]}...")
        print(f"Answer: {a2}\n")
        print("---")
