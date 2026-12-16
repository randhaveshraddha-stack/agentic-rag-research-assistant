"""Agent State Definition

Defines the state structure for the LangGraph agent workflow.
The agent state tracks the question, steps taken, evidence gathered, and final answer.
"""

from typing import List, Dict, Any, Optional, TypedDict
from enum import Enum


class AgentStep(Enum):
    """Enum representing the possible steps an agent can take."""
    PLAN = "plan"
    SEARCH_DOCUMENT = "search_document"
    SEARCH_WEB = "search_web"
    QUERY_DATABASE = "query_database"
    GRADE_EVIDENCE = "grade_evidence"
    RETRIEVE_AGAIN = "retrieve_again"
    FINALIZE = "finalize"


class AgentState(TypedDict):
    """The state type for the agent workflow.
    
    Attributes:
        question: The original user question
        steps: List of steps taken (each step is a dict with step_type, results, etc.)
        current_step: The current step being executed
        evidence: Dictionary of evidence gathered from various sources
        answer: The final synthesized answer
        metadata: Additional metadata (cost, tokens, etc.)
    """
    question: str
    steps: List[Dict[str, Any]]
    completed_steps: List[int]
    current_step: str
    evidence: Dict[str, Any]
    retries: int
    trace: List[Dict[str, Any]]
    answer: str
    metadata: Dict[str, Any]