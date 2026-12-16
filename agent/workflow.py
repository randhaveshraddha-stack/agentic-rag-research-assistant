"""Main LangGraph Agent Workflow

The core agent that plans, executes, and grades evidence in a loop
until it has enough information to answer the user's question.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from tools import DocumentSearchTool, WebSearchTool, DatabaseQueryTool
from ..agent.state import AgentState, AgentStep
from ..agent.planner import QuestionPlanner
from ..agent.grader import EvidenceGrader

logger = logging.getLogger(__name__)


class AgenticRAGAgent:
    """LangGraph-based agentic RAG system.
    
    The agent follows this workflow:
    1. PLAN: Break down the question into sub-questions
    2. EXECUTE: Route each sub-question to the appropriate tool
    3. GRADE: Evaluate the evidence quality
    4. RETRIEVE: If evidence is weak, rewrite query and retrieve again
    5. SYNTHESIZE: Combine all evidence into a final answer
    """
    
    def __init__(self, 
                 llm_model: str = None,
                 max_steps: int = None,
                 max_tokens: int = None,
                 max_cost: float = None):
        self.llm_model = llm_model or os.getenv("DEFAULT_MODEL", "claude-3-5-sonnet-20240620")
        self.max_steps = max_steps or int(os.getenv("MAX_STEPS", "5"))
        self.max_tokens = max_tokens or int(os.getenv("MAX_TOKENS", "4096")
        self.max_cost = max_cost or float(os.getenv("MAX_COST", "0.10"))
        
        # Initialize components
        self.planner = QuestionPlanner(llm_model=self.llm_model)
        self.grader = EvidenceGrader()
        
        # Initialize tools (lazy - created when needed)
        self._document_tool = None
        self._web_tool = None
        self._db_tool = None
        
        # Build the workflow graph
        self._workflow = self._build_workflow()
        self._memory = MemorySaver()
        self._app = self._workflow.compile(checkpoint_saver=self._memory)
        
    @property
    def document_tool(self):
        """Lazy initialization of document search tool."""
        if self._document_tool is None:
            self._document_tool = DocumentSearchTool()
        return self._document_tool
    
    @property
    def web_tool(self):
        """Lazy initialization of web search tool."""
        if self._web_tool is None:
            self._web_tool = WebSearchTool()
        return self._web_tool
    
    @property
    def db_tool(self):
        """Lazy initialization of database query tool."""
        if self._db_tool is None:
            self._db_tool = DatabaseQueryTool()
        return self._db_tool
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow for the agent."""
        
        # Define the state graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("plan", self._plan_step)
        workflow.add_node("execute", self._execute_step)
        workflow.add_node("grade", self._grade_step)
        workflow.add_node("retrieve", self._retrieve_step)
        workflow.add_node("synthesize", self._synthesize_step)
        
        # Add edges (transitions)
        # Start -> plan
        workflow.set_entry_point("plan")
        
        # plan -> execute
        workflow.add_edge("plan", "execute")
        
        # execute -> grade
        workflow.add_edge("execute", "grade")
        
        # grade -> retrieve (if need retry) or synthesize (if enough evidence)
        workflow.add_conditional_edge(
            "grade",
            self._should_retrieve,
            {True: "retrieve", False: "synthesize"}
        )
        
        # retrieve -> grade (after re-retrieval)
        workflow.add_edge("retrieve", "grade")
        
        # grade -> synthesize (if now sufficient) or loop back
        workflow.add_conditional_edge(
            "grade",
            self._should_continue_or_end,
            {True: "synthesize", False: "retrieve"}  # Loop if still need more steps
        )
        
        # synthesize -> END
        workflow.add_edge("synthesize", END)
        
        return workflow
    
    def _plan_step(self, state: AgentState) -> AgentState:
        """Step 1: Plan the question decomposition."""
        question = state["question"]
        
        # Plan the decomposition
        plan = self.planner.plan(question)
        
        # Update state
        state["steps"] = plan["sub_questions"]
        state["current_step"] = AgentStep.PLAN.value
        state["metadata"] = plan.get("plan_metadata", {})
        
        logger.info(f"Planning complete: {len(plan['sub_questions'])} sub-questions")
        return state
    
    def _execute_step(self, state: AgentState) -> AgentState:
        """Step 2: Execute tool calls for each sub-question."""
        steps = state.get("steps", [])
        question = state["question"]
        evidence = state.setdefault("evidence", {})
        
        if not steps:
            # No sub-questions planned yet - do a quick plan
            plan = self.planner.plan(question)
            steps = plan["sub_questions"]
            state["steps"] = steps
        
        # Process each sub-question
        for i, step_info in enumerate(steps[:self.max_steps]):
            if i >= len(state.get("completed_steps", [])):
                tool_name = step_info.get("tool", "web")
                sub_question = step_info["question"]
                
                # Execute the appropriate tool
                result = self._execute_tool(tool_name, sub_question)
                
                # Store the result
                if "tool_results" not in evidence:
                    evidence["tool_results"] = []
                evidence["tool_results"].append({
                    "step": i,
                    "sub_question": sub_question,
                    "tool": tool_name,
                    "result": result
                })
                
                # Mark this step as completed
                if "completed_steps" not in state:
                    state["completed_steps"] = []
                state["completed_steps"].append(i)
        
        state["evidence"] = evidence
        state["current_step"] = AgentStep.EXECUTE.value
        
        return state
    
    def _execute_tool(self, tool_name: str, query: str) -> Dict[str, Any]:
        """Execute a specific tool with the given query."""
        
        if tool_name == "document":
            result = self.document_tool.search(query, k=3)
            return {
                "type": "document_search",
                "results": result,
                "source": "vector_db"
            }
        elif tool_name == "web":
            result = self.web_tool.search(query, max_results=3)
            return {
                "type": "web_search",
                "results": result,
                "source": "web"
            }
        elif tool_name == "database":
            result = self.db_tool.execute_query(query)
            return {
                "type": "database_query",
                "results": result,
                "source": "database"
            }
        else:
            # Default to web search
            result = self.web_tool.search(query, max_results=3)
            return {
                "type": "web_search",
                "results": result,
                "source": "web"
            }
    
    def _grade_step(self, state: AgentState) -> AgentState:
        """Step 3: Grade the retrieved evidence."""
        evidence = state.get("evidence", {})
        tool_results = evidence.get("tool_results", [])
        
        if not tool_results:
            # No evidence yet
            state["metadata"] = state.get("metadata", {})
            state["metadata"]["grading"] = "no_evidence"
            state["current_step"] = AgentStep.GRADE.value
            return state
        
        # Grade each tool result
        grades = []
        for result in tool_results:
            sub_question = result["sub_question"]
            for res in result["result"].get("results", []):
                grade = self.grader.grade_evidence(sub_question, {
                    "content": res.get("content", ""),
                    "similarity_score": res.get("score", 0.5),
                    "source": res.get("title", "unknown")
                })
                grades.append(grade)
        
        # Determine if we have sufficient evidence
        sufficient = any(g["grade"] == "PASS" for g in grades) or len(grades) >= 2
        
        state["metadata"] = state.get("metadata", {})
        state["metadata"]["grading"] = grades
        state["current_step"] = AgentStep.GRADE.value
        
        # Store grading results for the next step
        state["evidence"]["grades"] = grades
        state["evidence"]["sufficient"] = sufficient
        
        logger.info(f"Grading complete: {sum(1 for g in grades if g['grade'] == 'PASS')}/{len(grades)} PASS")
        return state
    
    def _should_retrieve(self, state: AgentState) -> bool:
        """Check if we need to retry retrieval based on grading."""
        grades = state.get("evidence", {}).get("grades", [])
        
        # Need retry if any grade is FAIL
        if any(g["grade"] == "FAIL" for g in grades):
            return True
            
        # Need more sources if below threshold
        if not any(g["grade"] == "PASS" for g in grades) and len(grades) < 2:
            return True
            
        return False
    
    def _should_continue_or_end(self, state: AgentState) -> bool:
        """Determine if we should synthesize or continue retrieving."""
        metadata = state.get("metadata", {})
        steps_completed = len(state.get("completed_steps", []))
        
        # Check step limit
        if steps_completed >= self.max_steps:
            return True  # Enough steps, synthesize
            
        # Check if we have sufficient evidence
        grades = state.get("evidence", {}).get("grades", [])
        if any(g["grade"] == "PASS" for g in grades):
            return True  # Have good evidence, synthesize
            
        # Check cost limit
        cost = metadata.get("cost", 0)
        if cost and cost > self.max_cost:
            return True  # Over budget, synthesize with what we have
            
        return False  # Continue retrieving
    
    def _retrieve_step(self, state: AgentState) -> AgentState:
        """Step 4: Rewrite query and retrieve again if needed."""
        grades = state.get("evidence", {}).get("grades", [])
        question = state["question"]
        
        # Find the first FAIL grade and retry
        for i, grade in enumerate(grades):
            if grade["grade"] == "FAIL":
                sub_question = grade.get("reason", "")
                # Get the original sub-question from the steps
                steps = state.get("steps", [])
                if i < len(steps):
                    rewritten = self.grader._rewrite_query(steps[i]["question"], {
                        "similarity_score": grade.get("score", 0.3)
                    })
                    # Mark for re-retrieval
                    grade["rewritten_query"] = rewritten
                    
        logger.info("Retrieval retry triggered")
        return state
    
    def _synthesize_step(self, state: AgentState) -> AgentState:
        """Step 5: Synthesize the final answer from all evidence."""
        evidence = state.get("evidence", {})
        tool_results = evidence.get("tool_results", [])
        question = state["question"]
        
        # Collect all relevant evidence
        all_snippets = []
        for result in tool_results:
            for res in result.get("result", {}).get("results", []):
                all_snippets.append({
                    "content": res.get("content", ""),
                    "source": res.get("title", "unknown"),
                    "tool": result["tool"]
                })
        
        # Synthesize answer using LLM (placeholder - would call actual LLM)
        answer = self._synthesize_answer(question, all_snippets)
        
        # Build final answer with citations
        citations = self._build_citations(all_snippets)
        final_answer = f"{answer}\n\n**Citations:**\n{citations}"
        
        state["answer"] = final_answer
        state["current_step"] = AgentStep.FINALIZE.value
        state["metadata"] = state.get("metadata", {})
        state["metadata"]["synthesized"] = True
        
        logger.info("Answer synthesized successfully")
        return state
    
    def _synthesize_answer(self, question: str, snippets: List[Dict]) -> str:
        """Synthesize a final answer from evidence snippets."""
        if not snippets:
            return "I couldn't find sufficient evidence to answer this question."
        
        # Simple synthesis - in production would use LLM
        # Just concatenate the most relevant snippets
        sorted_snippets = sorted(snippets, key=lambda x: x.get("relevance", 0), reverse=True)
        
        answer_parts = []
        for i, snippet in enumerate(sorted_snippets[:3]):  # Top 3 snippets
            content = snippet.get("content", "")[:200]  # First 200 chars
            source = snippet.get("source", "unknown")
            answer_parts.append(f"[{i+1}] From {source}: {content}...")
        
        synthesis = "Based on the retrieved evidence: " + " ".join(answer_parts)
        return synthesis
    
    def _build_citations(self, snippets: List[Dict]) -> str:
        """Build citation string from snippets."""
        citations = []
        for i, snippet in enumerate(snippets[:5]):  # Top 5 citations
            source = snippet.get("source", "unknown")
            content = snippet.get("content", "")[:100]
            citations.append(f"[{i+1}]: {source} - {content}...")
        return "\n".join(citations)
    
    def ask(self, question: str, max_steps: int = None) -> Dict[str, Any]:
        """Run the agent on a question.
        
        Args:
            question: The user's question
            max_steps: Maximum number of agent steps (overrides default)
            
        Returns:
            Dict with 'answer', 'steps', 'metadata', and 'trace'
        """
        # Override max_steps if provided
        if max_steps:
            self.max_steps = max_steps
            
        # Initialize state
        initial_state: AgentState = {
            "question": question,
            "steps": [],
            "current_step": "",
            "evidence": {},
            "answer": "",
            "metadata": {}
        }
        
        # Run the workflow
        try:
            result = self._app.invoke(initial_state, {"recursion_limit": self.max_steps + 10})
            
            return {
                "answer": result.get("answer", "No answer generated"),
                "steps": result.get("steps", []),
                "trace": self._get_trace(result),
                "metadata": result.get("metadata", {})
            }
            
        except Exception as e:
            logger.error(f"Agent error: {e}")
            return {
                "answer": f"Error processing question: {str(e)}",
                "steps": [],
                "trace": [],
                "metadata": {"error": str(e)}
            }
    
    def _get_trace(self, result: Dict) -> List[Dict]:
        """Extract the execution trace from the result."""
        trace = []
        steps = result.get("steps", [])
        for i, step in enumerate(steps):
            trace.append({
                "step": i,
                "step_type": step.get("current_step", ""),
                "metadata": step.get("metadata", {})
            })
        return trace