# Agentic RAG Research Assistant

**Project 07: Advanced Build time: 2 weeks**

A RAG system where an agent plans the work: it breaks a hard question into steps,
chooses between sources (documents, web, database), checks its own answer and
retrieves again when the evidence is weak.

## What You Will Build

A sophisticated RAG system with an agent that:
- Breaks complex questions into sub-questions
- Routes each sub-question to the right tool (documents, web, database)
- Grades retrieved evidence and retrieves again when weak
- Combines evidence into one answer with citations
- Has limits: max steps, tokens, and cost per question
- Can compare with a simple single-pass RAG baseline

## Tech Stack

- Python
- LangGraph or LlamaIndex agents
- Vector DB (Chroma/Qdrant)
- Tavily web search
- Claude / OpenAI API
- Pydantic for data validation

## Step-by-Step Build Plan

1. Give the agent tools: search documents, search the web and query a database.
2. Let it split a complex question into sub-questions.
3. Route each sub-question to the right tool.
4. Grade the retrieved evidence: if it is weak, rewrite the query and retrieve again.
5. Combine the evidence into one answer with citations.
6. Add limits: a maximum number of steps, tokens and cost per question.
7. Compare with a simple single-pass RAG baseline.

## How to Make It Stand Out

- Show a trace of the agent's plan and steps
- Test multi-hop questions that need two sources
- Measure the extra cost of the agent

## How to Measure It

| Metric | Description |
|--------|-------------|
| **Multi-hop accuracy** | Does the agent answer multi-hop questions correctly? |
| **Steps per question** | How many steps does the agent take on average? |
| **Retrieval retries** | How often does the agent need to retry retrieval? |
| **Cost vs baseline** | Additional cost compared to simple RAG |
| **Latency** | Total time to answer |

## How to Say It in an Interview

> "For multi-hop questions the agent beat single-pass RAG, but it cost more, so I added step and cost limits and only use it when the question needs it."

## Project Structure

```
agentic_rag/
├── __init__.py
├── config.py          # Configuration and API keys
├── tools/             # Search and database tools
│   ├── __init__.py
│   ├── document.py    # Document search tool
│   ├── web.py         # Web search tool (Tavily)
│   └── database.py    # Database query tool
├── agent/             # LangGraph agent workflow
│   ├── __init__.py
│   ├── state.py       # Agent state definition
│   ├── planner.py     # Question decomposition
│   ├── executor.py    # Tool execution
│   └── grader.py      # Evidence grading and retry
├── baseline/          # Simple single-pass RAG baseline
├── tests/             # Test scripts
│   ├── __init__.py
│   ├── test_multi_hop.py
│   └── test_cost_comparison.py
├── utils/             # Utilities
│   ├── __init__.py
│   ├── cost.py        # Cost tracking
│   └── logging.py     # Trace logging
└── main.py            # Entry point
```

## Getting Started

1. Install dependencies: `pip install -r requirements.txt`
2. Set up API keys in `.env` file
3. Run: `python main.py "your question here"`