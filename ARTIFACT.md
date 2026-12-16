# Agentic RAG Research Assistant - Project 07

**Advanced Build time: 2 weeks**

A RAG system where an agent plans the work: it breaks a hard question into steps,
chooses between sources (documents, web, database), checks its own answer and
retrieves again when the evidence is weak.

## Project Structure

```
agentic_rag/
├── __init__.py                  # Package initialization
├── config.py                    # Configuration and API keys
├── requirements.txt             # Python dependencies
├── .env                       # Environment variables template
├── README.md                    # Project overview
├── _internal/                   # Internal files
│   └── config.py                # Core configuration
├── tools/                       # Search and database tools
│   ├── __init__.py
│   ├── document.py             # Document search via vector DB
│   ├── web.py                  # Web search via Tavily API
│   └── database.py             # Database query tool
├── agent/                      # LangGraph agent workflow
│   ├── __init__.py
│   ├── state.py                # Agent state definition (TypedDict)
│   ├── planner.py              # Question decomposition
│   ├── grader.py               # Evidence grading and retry logic
│   └── workflow.py             # LangGraph workflow compilation
├── baseline/                   # Simple RAG baseline
│   └── simple_rag.py           # Single-pass RAG for comparison
└── main.py                     # CLI entry point
```

## Core Components

### 1. Tools Module
- **DocumentSearchTool**: Searches vector database of document chunks
- **WebSearchTool**: Tavily web search with domain filtering
- **DatabaseQueryTool**: SQL query execution (SQLite/PostgreSQL)

### 2. Agent Architecture (LangGraph)
The agent follows a cyclic workflow:

```
plan → execute → grade → (retrieve/synthesize)
     ↑              |
     └────loop─────┘
```

**Key States:**
- **PLAN**: Decompose complex questions into sub-questions using QuestionPlanner
- **EXECUTE**: Route each sub-question to the appropriate tool (document/web/database)
- **GRADE**: Evaluate evidence quality using EvidenceGrader (relevance, completeness, source quality)
- **RETRIEVE**: If evidence weak, rewrite query and re-retrieve
- **SYNTHESIZE**: Combine evidence into final answer with citations

### 3. Question Planner
- Breaks multi-hop questions into 2+ sub-questions
- Determines optimal tool routing for each sub-question
- Estimates number of retrieval hops needed

### 4. Evidence Grader
- Scores relevance (vector similarity + term overlap)
- Scores completeness (how well evidence answers sub-question)
- Scores source quality (.edu/.gov = high, blogs = low)
- Triggers retry if score < threshold or too few sources

### 5. Cost & Step Limits
- `MAX_STEPS`: Maximum agent steps (default: 5)
- `MAX_COST`: Maximum cost in USD (default: $0.10)
- `RELEVANCE_THRESHOLD`: Minimum evidence quality (default: 0.5)
- Automatic comparison with simple RAG baseline

## How It Works: Example Flow

**User Question**: "What is the capital of France and its population?"

1. **PLAN**: Creates 2 sub-questions:
   - "What is the capital of France?"
   - "What is the population of France?"

2. **EXECUTE**: Routes to document search for both

3. **GRADE**: Both get PASS scores (relevance 0.8+, good sources)

4. **SYNTHESIZE**: Combines into: "Paris is the capital of France with population ~67 million"

5. **CITATIONS**: Provides source references

## How to Measure (Per Project Specifications)

| Metric | Measurement |
|--------|-------------|
| **Multi-hop accuracy** | % of multi-hop questions answered correctly |
| **Steps per question** | Average agent steps per question |
| **Retrieval retries** | How often evidence grading triggers re-retrieval |
| **Cost vs baseline** | Additional cost compared to simple RAG |
| **Latency** | Total time from question to answer |

## Interview Talking Point

> "For multi-hop questions the agent beat single-pass RAG, but it cost more, so I added step and cost limits and only use it when the question needs it."

## Testing

Run the system:

```bash
python main.py "What is the capital of France and its population?"
```

Or compare with baseline:

```bash
python main.py "Your multi-hop question" --compare
```

## Dependencies

See `requirements.txt` for full list. Key packages:
- langgraph (agent workflow)
- tavily-python (web search)
- chromadb/qdrant (vector DB)
- pydantic (data validation)
- numpy (embeddings)

## Next Steps for Full Implementation

1. Set up API keys in `.env` file
2. Index documents into vector database
3. Choose LLM (Claude/OpenAI) and configure
4. Test with multi-hop questions
5. Measure and optimize step/cost limits
6. Compare performance against baseline