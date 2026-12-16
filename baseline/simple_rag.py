"""Simple Single-Pass RAG Baseline

A basic RAG system that retrieves documents once and answers without
the agentic planning/retrieval loop. This is used for comparison.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class SimpleRAG:
    """Simple single-pass RAG baseline for comparison."""
    
    def __init__(self, 
                 vector_db_path: str = None,
                 llm_model: str = None,
                 document_tool=None):
        self.vector_db_path = vector_db_path or os.getenv("VECTOR_DB_PATH", "data/vector_store")
        self.llm_model = llm_model or os.getenv("DEFAULT_MODEL", "claude-3-5-sonnet-20240620")
        
        # Initialize document search
        if document_tool is not None:
            self.search_tool = document_tool
        else:
            from tools import DocumentSearchTool
            self.search_tool = DocumentSearchTool(vector_db_path=self.vector_db_path)
        
    def answer(self, question: str, k: int = 5) -> Dict[str, Any]:
        """Answer a question using simple single-pass RAG.
        
        Args:
            question: The user's question
            k: Number of documents to retrieve
            
        Returns:
            Dict with 'answer', 'citations', and 'metadata'
        """
        # Step 1: Retrieve documents
        docs = self.search_tool.search(question, k=k)
        
        if not docs:
            return {
                "answer": "No relevant documents found to answer this question.",
                "citations": [],
                "metadata": {"steps": 1, "retrievals": 1, "cost": 0}
            }
        
        # Step 2: Synthesize answer from retrieved docs
        answer = self._synthesize_simple(question, docs)
        
        # Step 3: Build citations
        citations = self._build_citations(docs)
        
        # Step 4: Track metadata
        metadata = {
            "steps": 1,  # Single pass
            "retrievals": 1,
            "cost": self._estimate_cost(question, k),
            "num_docs": len(docs)
        }
        
        return {
            "answer": answer,
            "citations": citations,
            "metadata": metadata
        }
    
    def _synthesize_simple(self, question: str, docs: List[Dict]) -> str:
        """Simple synthesis of answer from documents."""
        if not docs:
            return "No relevant information found."
        
        # Take the top doc's content and combine with question
        top_doc = docs[0]
        content = top_doc.get("content", "")[:300]
        return f"Based on the retrieved document: {content}..."
    
    def _build_citations(self, docs: List[Dict]) -> str:
        """Build citations from retrieved documents."""
        citations = []
        for i, doc in enumerate(docs[:3], 1):
            source = doc.get("metadata", {}).get("source", "unknown")
            citations.append(f"[{i}]: {source}")
        return "\n".join(citations)
    
    def _estimate_cost(self, question: str, k: int) -> float:
        """Estimate the cost of answering the question."""
        # Rough estimation based on retrieval and generation
        # In production would use actual token counts and model pricing
        retrieval_cost = 0.001 * k  # $0.001 per document search
        generation_cost = 0.01  # $0.01 for response generation
        return retrieval_cost + generation_cost


def compare_with_basic_rag(question: str, agentic_agent, k: int = 5) -> Dict[str, Any]:
    """Compare agentic RAG with simple RAG baseline.
    
    Args:
        question: The question to ask
        agentic_agent: Initialized AgenticRAGAgent
        k: Number of documents to retrieve
        
    Returns:
        Comparison dict with metrics
    """
    # Run simple RAG
    from baseline import SimpleRAG
    simple_rag = SimpleRAG(document_tool=agentic_agent.document_tool)
    basic_result = simple_rag.answer(question, k=k)
    
    # Run agentic RAG
    agent_result = agentic_agent.ask(question, max_steps=5)
    agent_meta = agent_result.get("metadata", {})
    agent_cost = agent_meta.get("cost", 0.0)
    agent_steps = agent_meta.get("steps_executed", len(agent_result.get("steps", [])))
    
    # Build comparison
    comparison = {
        "question": question,
        "basic_rag": {
            "answer": basic_result["answer"],
            "citations": basic_result["citations"],
            "steps": basic_result["metadata"]["steps"],
            "retrievals": basic_result["metadata"]["retrievals"],
            "cost": basic_result["metadata"]["cost"]
        },
        "agentic_rag": {
            "answer": agent_result["answer"],
            "citations": agent_result.get("trace", []),
            "steps": agent_steps,
            "retrievals": agent_meta.get("retrievals", 1),
            "retries": agent_meta.get("retries", 0),
            "cost": agent_cost,
            "latency_ms": agent_meta.get("latency_ms", 0.0),
        },
        "metrics": {
            "extra_cost": agent_cost - basic_result["metadata"]["cost"],
            "extra_steps": agent_steps - basic_result["metadata"]["steps"],
            "improvement": (
                "agent decomposed multi-hop query & graded evidence"
                if agent_steps > 1
                else "single-hop comparable to baseline"
            ),
        }
    }
    
    return comparison