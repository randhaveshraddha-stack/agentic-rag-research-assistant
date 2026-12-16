"""Agentic RAG Research Assistant - Main Entry Point

Allows running the agentic RAG system from the command line.
"""

import argparse
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agent.workflow import AgenticRAGAgent
from baseline.simple_rag import compare_with_basic_rag


def main():
    """Main CLI entry point for the agentic RAG system."""
    parser = argparse.ArgumentParser(
        description="Agentic RAG Research Assistant"
    )
    
    parser.add_argument(
        "question",
        type=str,
        nargs="?",
        default="",
        help="The question to ask the agentic RAG system"
    )
    
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of agent steps (default: from config)"
    )
    
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare with simple RAG baseline"
    )
    
    parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Maximum cost in USD (overrides config)"
    )
    
    parser.add_argument(
        "--question-file",
        type=str,
        default=None,
        help="File containing questions to test (one per line)"
    )
    
    args = parser.parse_args()
    
    # Get the question
    if args.question_file:
        try:
            with open(args.question_file, "r") as f:
                questions = [q.strip() for q in f.readlines() if q.strip()]
        except FileNotFoundError:
            print(f"Error: File '{args.question_file}' not found")
            sys.exit(1)
    elif args.question:
        questions = [args.question]
    else:
        # Default demo question
        questions = [
            "What is the capital of France and its population?",
            "Who wrote '1984' and what are the main themes of the novel?",
            "What are the current trends in renewable energy adoption?"
        ]
    
    # Initialize the agentic RAG agent
    print("Initializing Agentic RAG Agent...")
    agent = AgenticRAGAgent(
        max_steps=args.max_steps or 5,
        max_cost=args.max_cost or 0.10
    )
    
    # Process each question
    for i, question in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"Question {i}/{len(questions)}: {question}")
        print(f"{'='*60}")
        
        # Run the agent
        result = agent.ask(question, max_steps=args.max_steps or 5)
        
        # Display the answer
        print("\n--- ANSWER ---")
        print(result["answer"])
        
        # Display metadata
        metadata = result.get("metadata", {})
        if metadata:
            print("\n--- METADATA ---")
            for key, value in metadata.items():
                print(f"  {key}: {value}")
        
        # Display trace if available
        trace = result.get("trace", [])
        if trace:
            print("\n--- TRACE ---")
            for step in trace:
                details = {k: v for k, v in step.items() if k not in ("step", "step_type")}
                print(f"  Step {step.get('step')}: {step.get('step_type')} -> {details}")
        
        # Compare with baseline if requested
        if args.compare:
            print("\n--- COMPARISON WITH SIMPLE RAG BASELINE ---")
            comparison = compare_with_basic_rag(question, agent, k=3)
            
            print(f"Simple RAG steps:  {comparison['basic_rag']['steps']} | cost: ${comparison['basic_rag']['cost']:.4f}")
            print(f"Agentic RAG steps: {comparison['agentic_rag']['steps']} | retries: {comparison['agentic_rag']['retries']} | cost: ${comparison['agentic_rag']['cost']:.4f} | latency: {comparison['agentic_rag']['latency_ms']} ms")
            print(f"Extra cost: ${comparison['metrics']['extra_cost']:.4f}")
            print(f"Assessment: {comparison['metrics']['improvement']}")
        
        # Stop if this was the only question
        if not args.question_file and i == len(questions):
            break
    
    print("\n--- DONE ---")


if __name__ == "__main__":
    main()