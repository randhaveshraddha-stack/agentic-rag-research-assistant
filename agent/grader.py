"""Evidence Grader

Grades retrieved evidence and determines if retrieval should be retried.
The grader checks for: relevance, completeness, confidence, and source quality.
If evidence is weak, it triggers a query rewrite and re-retrieval.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class EvidenceGrader:
    """Grades retrieved evidence and determines retrieval retry logic.
    
    The grader evaluates evidence based on:
    1. Relevance to the sub-question
    2. Completeness (does it answer the question?)
    3. Confidence score
    4. Source quality/reliability
    """
    
    def __init__(self, relevance_threshold: float = 0.5, min_sources: int = 2):
        self.relevance_threshold = float(os.getenv("RELEVANCE_THRESHOLD", str(relevance_threshold)))
        self.min_sources = min_sources
        
    def grade_evidence(self, 
                       sub_question: str, 
                       evidence: Dict[str, Any]) -> Dict[str, Any]:
        """Grade the evidence for a sub-question.
        
        Args:
            sub_question: The sub-question being answered
            evidence: Dict with 'content', 'source', 'similarity_score', etc.
            
        Returns:
            Dict with 'grade', 'reason', 'should_retry', and 'rewritten_query'
        """
        relevance_score = evidence.get("similarity_score", 0.0)
        content = evidence.get("content", "")
        source = evidence.get("source", "unknown")
        
        # Calculate grades
        relevance_grade = self._grade_relevance(relevance_score, sub_question, content)
        completeness_grade = self._grade_completeness(sub_question, content)
        source_grade = self._grade_source(source)
        
        # Overall grade
        overall_score = (relevance_grade + completeness_grade + source_grade) / 3
        
        # Determine if retry is needed
        should_retry = overall_score < self.relevance_threshold or self._needs_more_sources(evidence)
        
        # If retry needed, generate a rewritten query
        rewritten_query = ""
        if should_retry:
            rewritten_query = self._rewrite_query(sub_question, evidence)
            
        # Build reasoning
        reasons = []
        if relevance_grade < 0.5:
            reasons.append(f"Low relevance (score: {relevance_score:.2f})")
        if completeness_grade < 0.5:
            reasons.append("Incomplete evidence - doesn't fully answer the sub-question")
        if source_grade < 0.5:
            reasons.append(f"Low-quality source: {source}")
            
        result = {
            "grade": "PASS" if overall_score >= self.relevance_threshold else "FAIL",
            "score": overall_score,
            "relevance_score": relevance_score,
            "completeness_score": completeness_grade,
            "source_quality": source_grade,
            "should_retry": should_retry,
            "reason": "; ".join(reasons) if reasons else "Evidence is sufficient",
            "rewritten_query": rewritten_query
        }
        
        logger.info(f"Evidence graded: {result['grade']} (score: {overall_score:.2f}) for: {sub_question[:50]}...")
        return result
    
    def _grade_relevance(self, similarity_score: float, sub_question: str, content: str) -> float:
        """Grade relevance based on similarity score and content match."""
        # Base score from vector similarity
        base = similarity_score
        
        # Boost if key terms from sub-question appear in content
        sub_terms = set(sub_question.lower().split())
        content_terms = set(content.lower().split())
        if sub_terms & content_terms:
            base = min(base + 0.1, 1.0)  # Small boost for term overlap
            
        return base
    
    def _grade_completeness(self, sub_question: str, content: str) -> float:
        """Grade how completely the evidence answers the sub-question."""
        q_lower = sub_question.lower()
        c_lower = content.lower()
        
        # Check if question words have corresponding answers in content
        completeness = 0.0
        
        # Simple heuristic: count question terms found in answer
        question_terms = [t for t in q_lower.split() if t.isalpha() and len(t) > 2]
        found_terms = [t for t in question_terms if t in c_lower]
        
        if question_terms:
            completeness = min(len(found_terms) / len(question_terms), 1.0)
        else:
            completeness = 0.5  # Default if no specific terms to check
            
        return completeness
    
    def _grade_source(self, source: str) -> float:
        """Grade the quality of the source."""
        # Simple heuristic based on source name
        source_lower = source.lower()
        
        # High-quality sources
        high_quality = [".edu", ".gov", "wikipedia", "scholar", "research"]
        # Low-quality sources
        low_quality = ["blog", "forum", "social", "spam"]
        
        score = 0.5  # Default medium quality
        
        for hq in high_quality:
            if hq in source_lower:
                score = 1.0
                break
                
        for lq in low_quality:
            if lq in source_lower:
                score = 0.2
                break
                
        return score
    
    def _needs_more_sources(self, evidence: Dict[str, Any]) -> bool:
        """Check if we need more sources based on current evidence."""
        # If we have very few sources, we might need more
        num_sources = evidence.get("num_sources", 1)
        return num_sources < self.min_sources
    
    def _rewrite_query(self, sub_question: str, evidence: Dict[str, Any]) -> str:
        """Generate a rewritten query based on the original and current evidence."""
        original = sub_question
        relevance_score = evidence.get("similarity_score", 0.0)
        
        # If relevance is low, expand the query with related terms
        if relevance_score < 0.5:
            # Extract key nouns from the sub-question as expansion terms
            terms = original.split()
            expanded = original
            # Add "definition" or "overview" if looking for concepts
            if "what" in original.lower():
                expanded = f"What is an overview of {original}?"
            elif "how" in original.lower():
                expanded = f"How does {original} work?"
            else:
                expanded = f"{original} detailed explanation"
                
        else:
            # Small tweak to focus the query
            expanded = original
            
        return expanded