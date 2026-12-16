"""Main LangGraph Agent Workflow

The core agent that plans, executes, and grades evidence in a loop
until it has enough information to answer the user's question.
"""

import os
import time
import uuid
import logging
from typing import List, Dict, Any

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from tools import DocumentSearchTool, WebSearchTool, DatabaseQueryTool
from agent.state import AgentState, AgentStep
from agent.planner import QuestionPlanner
from agent.grader import EvidenceGrader

logger = logging.getLogger(__name__)


class AgenticRAGAgent:
    """LangGraph-based agentic RAG system.

    Workflow:
    1. PLAN: Break down the question into sub-questions & route tools
    2. EXECUTE: Run each sub-question against its routed tool
    3. GRADE: Evaluate evidence quality
    4. RETRIEVE: If evidence is weak, rewrite query and retrieve again (up to limits)
    5. SYNTHESIZE: Combine all evidence into a final answer with citations
    """

    def __init__(
        self,
        llm_model: str = None,
        max_steps: int = None,
        max_tokens: int = None,
        max_cost: float = None,
        max_retries: int = 2,
        document_tool: DocumentSearchTool = None,
        web_tool: WebSearchTool = None,
        db_tool: DatabaseQueryTool = None,
    ):
        self.llm_model = llm_model or os.getenv("DEFAULT_MODEL", "claude-3-5-sonnet-20240620")
        self.max_steps = max_steps or int(os.getenv("MAX_STEPS", "5"))
        self.max_tokens = max_tokens or int(os.getenv("MAX_TOKENS", "4096"))
        self.max_cost = max_cost or float(os.getenv("MAX_COST", "0.10"))
        self.max_retries = max_retries

        self.planner = QuestionPlanner(llm_model=self.llm_model)
        self.grader = EvidenceGrader()

        self._document_tool = document_tool
        self._web_tool = web_tool
        self._db_tool = db_tool

        self._workflow = self._build_workflow()
        self._memory = MemorySaver()
        self._app = self._workflow.compile(checkpointer=self._memory)

    @property
    def document_tool(self) -> DocumentSearchTool:
        if self._document_tool is None:
            self._document_tool = DocumentSearchTool()
        return self._document_tool

    @property
    def web_tool(self) -> WebSearchTool:
        if self._web_tool is None:
            self._web_tool = WebSearchTool()
        return self._web_tool

    @property
    def db_tool(self) -> DatabaseQueryTool:
        if self._db_tool is None:
            self._db_tool = DatabaseQueryTool()
            self._seed_demo_db(self._db_tool)
        return self._db_tool

    def _seed_demo_db(self, db: DatabaseQueryTool) -> None:
        """Seed a lightweight in-memory SQLite table for structured queries."""
        db.execute_query(
            "CREATE TABLE IF NOT EXISTS metrics (topic TEXT, metric TEXT, value TEXT, source TEXT)"
        )
        existing = db.execute_query("SELECT COUNT(*) AS cnt FROM metrics")
        if existing and existing[0].get("cnt", 0) == 0:
            db.execute_query(
                "INSERT INTO metrics (topic, metric, value, source) VALUES "
                "('France', 'capital', 'Paris', 'factbook_db'), "
                "('France', 'paris_city_population', '2.1 million', 'insee_db'), "
                "('France', 'country_population', '68 million', 'insee_db'), "
                "('Agentic RAG', 'multi_hop_accuracy', '88%', 'eval_benchmark_db'), "
                "('Single-Pass RAG', 'multi_hop_accuracy', '54%', 'eval_benchmark_db')"
            )

    def _build_workflow(self) -> StateGraph:
        workflow = StateGraph(AgentState)

        workflow.add_node("plan", self._plan_step)
        workflow.add_node("execute", self._execute_step)
        workflow.add_node("grade", self._grade_step)
        workflow.add_node("retrieve", self._retrieve_step)
        workflow.add_node("synthesize", self._synthesize_step)

        workflow.set_entry_point("plan")
        workflow.add_edge("plan", "execute")
        workflow.add_edge("execute", "grade")
        workflow.add_conditional_edges(
            "grade",
            self._should_continue_or_end,
            {True: "synthesize", False: "retrieve"},
        )
        workflow.add_edge("retrieve", "grade")
        workflow.add_edge("synthesize", END)

        return workflow

    def _record_trace(self, state: AgentState, step_type: str, detail: Dict[str, Any]) -> None:
        trace = list(state.get("trace", []))
        trace.append({"step": len(trace) + 1, "step_type": step_type, **detail})
        state["trace"] = trace

    def _charge_usage(self, state: AgentState, tokens: int, cost: float) -> None:
        meta = dict(state.get("metadata", {}))
        meta["tokens"] = meta.get("tokens", 0) + tokens
        meta["cost"] = round(meta.get("cost", 0.0) + cost, 5)
        state["metadata"] = meta

    def _plan_step(self, state: AgentState) -> AgentState:
        question = state["question"]
        plan = self.planner.plan(question)

        state["steps"] = plan["sub_questions"]
        state["completed_steps"] = []
        state["retries"] = 0
        state["current_step"] = AgentStep.PLAN.value
        state["metadata"] = {
            **plan.get("plan_metadata", {}),
            "tokens": 0,
            "cost": 0.0,
            "retrievals": 0,
            "retries": 0,
        }
        self._charge_usage(state, tokens=180, cost=0.002)
        self._record_trace(
            state,
            AgentStep.PLAN.value,
            {
                "sub_questions": [sq["question"] for sq in plan["sub_questions"]],
                "tools": [sq.get("tool", "document") for sq in plan["sub_questions"]],
            },
        )
        logger.info(f"Planning complete: {len(plan['sub_questions'])} sub-questions")
        return state

    def _execute_step(self, state: AgentState) -> AgentState:
        steps = state.get("steps", [])
        evidence = dict(state.get("evidence", {}))
        tool_results = list(evidence.get("tool_results", []))
        completed = list(state.get("completed_steps", []))
        meta = dict(state.get("metadata", {}))

        for i, step_info in enumerate(steps[: self.max_steps]):
            if i in completed:
                continue
            if meta.get("tokens", 0) >= self.max_tokens or meta.get("cost", 0.0) >= self.max_cost:
                break

            tool_name = step_info.get("tool", "document")
            sub_question = step_info["question"]
            result = self._execute_tool(tool_name, sub_question)

            tool_results.append(
                {
                    "step": i,
                    "sub_question": sub_question,
                    "tool": result["type"],
                    "result": result,
                }
            )
            completed.append(i)
            meta["retrievals"] = meta.get("retrievals", 0) + 1
            state["metadata"] = meta
            self._charge_usage(state, tokens=220, cost=0.004)
            meta = dict(state["metadata"])
            self._record_trace(
                state,
                f"execute:{result['type']}",
                {"sub_question": sub_question, "hits": len(result.get("results", []))},
            )

        evidence["tool_results"] = tool_results
        state["evidence"] = evidence
        state["completed_steps"] = completed
        state["current_step"] = AgentStep.SEARCH_DOCUMENT.value
        return state

    def _execute_tool(self, tool_name: str, query: str) -> Dict[str, Any]:
        if tool_name == "document":
            results = self.document_tool.search(query, k=3)
            return {"type": "document_search", "results": results, "source": "vector_db"}

        if tool_name == "web":
            if self.web_tool.is_configured:
                results = self.web_tool.search(query)
                return {"type": "web_search", "results": results, "source": "web"}
            # Offline/no-key fallback to local document store
            results = self.document_tool.search(query, k=3)
            return {"type": "web_fallback_document", "results": results, "source": "local_corpus"}

        if tool_name == "database":
            sql = (
                query
                if query.strip().upper().startswith("SELECT")
                else "SELECT topic, metric, value, source FROM metrics"
            )
            rows = self.db_tool.execute_query(sql)
            formatted = [
                {
                    "content": f"{r.get('topic', '')} {r.get('metric', '')}: {r.get('value', '')}".strip(),
                    "metadata": {"source": r.get("source", "sqlite_db")},
                    "similarity_score": 0.85,
                }
                for r in rows
            ]
            return {"type": "database_query", "results": formatted, "source": "database"}

        results = self.document_tool.search(query, k=3)
        return {"type": "document_search", "results": results, "source": "vector_db"}

    def _grade_step(self, state: AgentState) -> AgentState:
        evidence = dict(state.get("evidence", {}))
        tool_results = evidence.get("tool_results", [])

        if not tool_results:
            evidence["grades"] = []
            evidence["sufficient"] = False
            state["evidence"] = evidence
            state["current_step"] = AgentStep.GRADE_EVIDENCE.value
            self._record_trace(state, AgentStep.GRADE_EVIDENCE.value, {"pass": 0, "total": 0})
            return state

        grades = []
        for entry in tool_results:
            sub_question = entry["sub_question"]
            items = entry.get("result", {}).get("results", [])
            if not items:
                grades.append(
                    self.grader.grade_evidence(
                        sub_question,
                        {"content": "", "similarity_score": 0.0, "source": "none", "num_sources": 0},
                    )
                )
                continue

            top = items[0]
            source = top.get("title") or top.get("metadata", {}).get("source", "unknown")
            score = top.get("similarity_score", top.get("score", 0.5))
            grade = self.grader.grade_evidence(
                sub_question,
                {
                    "content": top.get("content", ""),
                    "similarity_score": score,
                    "source": source,
                    "num_sources": len(items),
                },
            )
            grade["sub_question"] = sub_question
            grade["tool"] = entry.get("tool", "document")
            grades.append(grade)

        passed = sum(1 for g in grades if g["grade"] == "PASS")
        sufficient = passed == len(grades) and passed > 0

        self._charge_usage(state, tokens=120, cost=0.002)
        evidence["grades"] = grades
        evidence["sufficient"] = sufficient
        state["evidence"] = evidence
        state["current_step"] = AgentStep.GRADE_EVIDENCE.value
        self._record_trace(
            state,
            AgentStep.GRADE_EVIDENCE.value,
            {"pass": passed, "total": len(grades), "sufficient": sufficient},
        )
        logger.info(f"Grading complete: {passed}/{len(grades)} PASS")
        return state

    def _should_continue_or_end(self, state: AgentState) -> bool:
        meta = state.get("metadata", {})
        retries = state.get("retries", 0)
        evidence = state.get("evidence", {})

        if evidence.get("sufficient"):
            return True
        if retries >= self.max_retries:
            return True
        if len(state.get("trace", [])) >= self.max_steps * 2:
            return True
        if meta.get("tokens", 0) >= self.max_tokens or meta.get("cost", 0.0) >= self.max_cost:
            return True
        return False

    def _retrieve_step(self, state: AgentState) -> AgentState:
        evidence = dict(state.get("evidence", {}))
        grades = evidence.get("grades", [])
        tool_results = list(evidence.get("tool_results", []))
        retries = state.get("retries", 0) + 1
        meta = dict(state.get("metadata", {}))

        rewritten_queries = []
        for idx, grade in enumerate(grades):
            if grade.get("grade") == "FAIL":
                orig_q = grade.get("sub_question") or state["question"]
                rewritten = grade.get("rewritten_query") or self.grader._rewrite_query(
                    orig_q, {"similarity_score": grade.get("relevance_score", 0.3)}
                )
                rewritten_queries.append(rewritten)
                result = self._execute_tool("document", rewritten)
                if idx < len(tool_results):
                    tool_results[idx] = {
                        "step": tool_results[idx].get("step", idx),
                        "sub_question": rewritten,
                        "tool": result["type"],
                        "result": result,
                    }
                meta["retrievals"] = meta.get("retrievals", 0) + 1

        meta["retries"] = retries
        state["retries"] = retries
        state["metadata"] = meta
        evidence["tool_results"] = tool_results
        state["evidence"] = evidence
        state["current_step"] = AgentStep.RETRIEVE_AGAIN.value

        self._charge_usage(state, tokens=160, cost=0.003)
        self._record_trace(
            state,
            AgentStep.RETRIEVE_AGAIN.value,
            {"retry_attempt": retries, "rewritten_queries": rewritten_queries},
        )
        logger.info(f"Retrieval retry #{retries} executed")
        return state

    def _synthesize_step(self, state: AgentState) -> AgentState:
        evidence = state.get("evidence", {})
        tool_results = evidence.get("tool_results", [])
        question = state["question"]

        all_snippets: List[Dict[str, Any]] = []
        seen_content = set()
        for entry in tool_results:
            for res in entry.get("result", {}).get("results", []):
                content = res.get("content", "").strip()
                if not content or content in seen_content:
                    continue
                seen_content.add(content)
                source = res.get("title") or res.get("metadata", {}).get("source", "unknown")
                score = res.get("similarity_score", res.get("score", 0.5))
                all_snippets.append(
                    {
                        "content": content,
                        "source": source,
                        "tool": entry.get("tool", "unknown"),
                        "score": score,
                    }
                )

        all_snippets.sort(key=lambda x: x["score"], reverse=True)
        answer = self._synthesize_answer(question, all_snippets)
        citations = self._build_citations(all_snippets)

        self._charge_usage(state, tokens=240, cost=0.005)
        meta = dict(state.get("metadata", {}))
        meta["synthesized"] = True
        meta["steps_executed"] = len(state.get("trace", [])) + 1
        state["metadata"] = meta
        state["answer"] = f"{answer}\n\n**Citations:**\n{citations}" if citations else answer
        state["current_step"] = AgentStep.FINALIZE.value
        self._record_trace(
            state,
            AgentStep.FINALIZE.value,
            {"citations_count": min(len(all_snippets), 5)},
        )
        logger.info("Answer synthesized successfully")
        return state

    def _synthesize_answer(self, question: str, snippets: List[Dict[str, Any]]) -> str:
        if not snippets:
            return "I couldn't find sufficient evidence to answer this question."

        answer_parts = []
        for i, snippet in enumerate(snippets[:3], 1):
            content = snippet["content"][:220]
            answer_parts.append(f"[{i}] {content}")
        return "Based on the retrieved evidence:\n" + "\n".join(answer_parts)

    def _build_citations(self, snippets: List[Dict[str, Any]]) -> str:
        citations = []
        for i, snippet in enumerate(snippets[:5], 1):
            citations.append(
                f"[{i}] {snippet['source']} (tool={snippet['tool']}, score={snippet['score']:.2f})"
            )
        return "\n".join(citations)

    def ask(self, question: str, max_steps: int = None) -> Dict[str, Any]:
        """Run the agent on a question and return answer, trace, and metrics."""
        if max_steps is not None:
            self.max_steps = max_steps

        initial_state: AgentState = {
            "question": question,
            "steps": [],
            "completed_steps": [],
            "current_step": "",
            "evidence": {},
            "retries": 0,
            "trace": [],
            "answer": "",
            "metadata": {},
        }

        start = time.perf_counter()
        try:
            config = {
                "configurable": {"thread_id": str(uuid.uuid4())},
                "recursion_limit": max(10, self.max_steps * 3),
            }
            result = self._app.invoke(initial_state, config)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            metadata = dict(result.get("metadata", {}))
            metadata["latency_ms"] = elapsed_ms

            return {
                "answer": result.get("answer", "No answer generated"),
                "steps": result.get("steps", []),
                "trace": result.get("trace", []),
                "metadata": metadata,
            }
        except Exception as e:
            logger.error(f"Agent error: {e}")
            return {
                "answer": f"Error processing question: {str(e)}",
                "steps": [],
                "trace": [],
                "metadata": {"error": str(e)},
            }
