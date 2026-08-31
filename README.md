# Governed AI Test Generation — Automotive IVI Validation

Two portfolio projects demonstrating the same underlying thesis: **AI can meaningfully accelerate automotive validation work, but only if governance — traceability, human review, and honest verification of safety-critical content — is built into the pipeline, not bolted on after.**

This repo reflects a career arc: 10+ years of automotive infotainment/cluster validation (manual test design → automation ownership → validation architecture), now extended into AI-augmented QA. The two projects below are the evidence for that extension, not just a claim on a resume.

## Projects

### [`jira-test-case-agent/`](./jira-test-case-agent) — Requirement-to-Test-Case Generation Agent

Takes a natural-language IVI requirement, classifies it into a fixed feature taxonomy (with a **no-guessing fallback** for genuinely ambiguous cases), generates a structured test case with category-specific safety guidance, attaches full requirement-to-evidence traceability, and creates a real Jira issue — always in a **pending-review** state, never pre-approved.

Includes a documented, real engineering finding: a taxonomy field silently drifting from a controlled value into free-text LLM paraphrase, caught and fixed at the schema level. 89% test coverage, 10 tests, all mocked (no live API calls in CI).

### [`rag-manual-demo/`](./rag-manual-demo) — RAG-over-Manual Demo with a Retrieval-Miss Ablation

A small RAG system answering questions from a synthetic vehicle-manual excerpt, built to test the same class of risk identified in **DeepTest 2026** (BMW's benchmark for LLM-based automotive assistants): does the system reliably surface safety warnings, or can they be silently dropped?

The core finding, backed by a controlled ablation: **the vulnerability lives in retrieval design, not in prompting.** A safety-conscious system prompt provides zero protection if the retrieval step never surfaces the warning chunk in the first place — reproduced identically across two different underlying models.

## How the two projects connect

The JIRA agent demonstrates governance on the **generation** side: constrained schemas, no-guess fallbacks, mandatory human review before anything is treated as final. The RAG demo demonstrates why governance has to extend to the **retrieval** side too — a well-intentioned safety instruction is not a substitute for verifying the right content actually reaches the model in the first place. Together, they cover the two places an AI-augmented validation pipeline can silently fail: what it generates, and what it retrieves.

## Repo structure

```
governed-ai-test-generation/
├── jira-test-case-agent/
│   ├── README.md          — architecture, ablation findings, known limitations
│   ├── pipeline.py
│   ├── test_pipeline.py
│   └── requirements.txt
└── rag-manual-demo/
    ├── README.md          — ablation findings, known limitations
    ├── rag_demo.py
    └── requirements.txt
```

Each subfolder is self-contained — its own README, its own dependencies, runnable independently.

## Tech stack (both projects)

Python · LangChain (LCEL) · Pydantic v2 · Groq (`openai/gpt-oss-120b`) · HuggingFace Embeddings · Google Colab. The JIRA agent additionally uses the Jira Cloud REST API v3 and pytest/pytest-cov.

## A note on how these were built

Both projects were built hands-on, with an AI assistant reviewing and checking rather than generating solutions to copy — including debugging real issues along the way (a mid-project model deprecation, a structured-output reliability gap, a taxonomy-drift bug). Each project's own README documents these honestly under "Known Limitations," rather than presenting either as a finished, gap-free system.

---

**Kumari Manjari Rani** · [LinkedIn](https://www.linkedin.com/in/kumarimanjarirani/) · Open to Dallas-area / remote opportunities
