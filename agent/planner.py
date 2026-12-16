"""Question Planner

Breaks down complex, multi-hop questions into simpler sub-questions.
Uses an LLM to decompose the question and determine which tools to use
for each sub-question.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class QuestionPlanner:
    """Plans a complex question by breaking it into sub-questions.
    
    The planner uses an LLM to:
    1. Analyze the user's question
    2. Decompose it into logical sub-questions
    3. Determine the appropriate tool for each sub-question
    4. Estimate the number of steps needed
    """
    
    def __init__(self, llm_model: str = None, max_sub_questions: int = 5):
        self.llm_model = llm_model or os.getenv("DEFAULT_MODEL", "claude-3-5-sonnet-20240620")
        self.max_sub_questions = max_sub_questions
        
    def plan(self, question: str) -> Dict[str, Any]:
        """Break down a complex question into sub-questions.
        
        Args:
            question: The user's original question
            
        Returns:
            Dict with 'sub_questions', 'tool_routing', and 'plan_metadata'
        """
        # In a real implementation, this would call an LLM
        # For now, we use rule-based decomposition
        
        sub_questions = self._decompose_question(question)
        tool_routing = self._determine_tools(sub_questions)
        
        plan = {
            "original_question": question,
            "sub_questions": sub_questions,
            "tool_routing": tool_routing,
            "step_count": len(sub_questions),
            "plan_metadata": {
                "llm_model": self.llm_model,
                "max_sub_questions": self.max_sub_questions
            }
        }
        
        logger.info(f"Planned {len(sub_questions)} sub-questions for: {question[:50]}...")
        return plan
    
    def _decompose_question(self, question: str) -> List[Dict[str, Any]]:
        """Decompose a question into sub-questions using heuristics.
        
        Returns a list of dicts with 'question', 'hops', and 'dependencies'.
        """
        # Simple heuristic-based decomposition for multi-hop questions
        sub_questions = []
        
        # Check for conjunctions (AND, OR) that suggest multiple sub-questions
        conjunctions = [" and ", " OR ", " then ", " also ", " plus "]
        
        # Check for question words that suggest multiple parts
        question_words = ["what", "where", "when", "who", "why", "how", "which"]
        
        q_lower = question.lower()
        
        # If there are clear conjunctions, split on them
        for conj in conjunctions:
            if conj in q_lower:
                parts = question.split(conj, 1)
                if len(parts) == 2:
                    left = self._create_sub_question(parts[0].strip(), question)
                    right = self._create_sub_question(parts[1].strip(), question)
                    if left not in sub_questions:
                        sub_questions.append(left)
                    if right not in sub_questions:
                        sub_questions.append(right)
                    return sub_questions
        
        # Check for question words that might indicate multiple aspects
        # e.g., "What is the capital and population of X?"
        found_aspects = []
        for word in question_words:
            if word in q_lower:
                # Simple check - look for patterns like "what is X's Y"
                found_aspects.append(word)
        
        if len(found_aspects) >= 2:
            # Create sub-questions for each aspect
            for aspect in found_aspects[:2]:
                sub_questions.append({
                    "question": f"What is the {aspect} of the subject in: {question}",
                    "hops": 1,
                    "dependencies": []
                })
            return sub_questions
        
        # Default: treat as single sub-question
        return [self._create_sub_question(question, question)]
    
    def _create_sub_question(self, text: str, original: str) -> Dict[str, Any]:
        """Create a sub-question dict from text."""
        return {
            "question": text if text.endswith("?") else f"{text}?",
            "hops": self._estimate_hops(text),
            "dependencies": []
        }
    
    def _estimate_hops(self, question: str) -> int:
        """Estimate the number of retrieval hops needed."""
        # Heuristic: count question words and conjunctions
        q_lower = question.lower()
        hops = 1  # Base case
        
        # Each major question word might need a separate hop
        for word in ["what", "where", "who", "when", "why"]:
            if f" {word} " in q_lower:
                hops += 1
        
        # Conjunctions add hops
        for conj in [" and ", " or "]:
            hops += q_lower.count(conj)
            
        return min(hops, 5)  # Cap at 5
    
    def _determine_tools(self, sub_questions: List[Dict[str, Any]]) -> Dict[str, str]:
        """Determine which tool to use for each sub-question."""
        tool_routing = {}
        
        for i, sq in enumerate(sub_questions):
            q = sq["question"].lower()
            
            # Heuristic routing based on question content
            if any(word in q for word in ["search", "web", "current", "latest", "news"]):
                tool_routing[i] = "web"
            elif any(word in q for word in ["document", "paper", "article", "text", "chapter"]):
                tool_routing[i] = "document"
            elif any(word in q for word in ["database", "sql", "table", "query", "record"]):
                tool_routing[i] = "database"
            else:
                # Default to web search for unknown questions
                tool_routing[i] = "web"
        
        return tool_routing