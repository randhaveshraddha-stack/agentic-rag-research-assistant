import sys
sys.path.insert(0, r'C:\Users\Acer\.gemini\antigravity\scratch\agentic_rag')
sys.path.insert(0, r'C:\Users\Acer\.gemini\antigravity\scratch\agentic_rag\_internal')

# Test basic functionality without the package import issue
from tools.document import DocumentSearchTool
from tools.web import WebSearchTool
from tools.database import DatabaseQueryTool
from agent.state import AgentState, AgentStep
from agent.planner import QuestionPlanner
from agent.grader import EvidenceGrader

print('All core modules import successfully')

# Test planner
planner = QuestionPlanner()
plan = planner.plan('What is the capital of France and its population?')
num_sub = len(plan['sub_questions'])
print(f'Planner test: {num_sub} sub-questions created')

# Test grader
grader = EvidenceGrader()
grade = grader.grade_evidence('capital of France', {
    'content': 'Paris is the capital of France with population 2.1 million',
    'similarity_score': 0.8,
    'source': 'wikipedia'
})
print(f'Grader test: {grade["grade"]} (score: {grade["score"]:.2f})')