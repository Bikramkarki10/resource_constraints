"""
Command-line entry point.

Usage:
    python -m src.cli --provider gemini --task "What is the capital of France?"
    python -m src.cli --provider ollama --task "Sum the first 50 primes."

Provider credentials/config are read from environment variables (see
.env.example): GEMINI_API_KEY for Gemini, OLLAMA_HOST/OLLAMA_MODEL for Ollama.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from src.agent import ReActAgent
from src.budget import BudgetCalculator
from src.llm_clients import LLMCallError, build_llm_client

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional for local convenience; Docker uses --env-file instead.


def main() -> int:
    parser = argparse.ArgumentParser(description="Resource-constrained ReAct agent.")
    parser.add_argument("--provider", choices=["gemini", "ollama"], required=True)
    parser.add_argument("--task", required=True, help="Natural-language task for the agent.")
    parser.add_argument("--max-calls", type=int, default=int(os.environ.get("MAX_LLM_CALLS", "10")),
                         help="Hard cap on LLM calls (default from MAX_LLM_CALLS env var, else 10).")
    parser.add_argument("--max-cost", type=float, default=float(os.environ.get("MAX_COST_USD", "0.20")),
                         help="Hard cap on dollar cost (default from MAX_COST_USD env var, else 0.20).")
    args = parser.parse_args()

    try:
        llm_client = build_llm_client(args.provider)
    except (ValueError, LLMCallError) as e:
        print(f"Failed to initialize provider '{args.provider}': {e}", file=sys.stderr)
        return 1

    budget = BudgetCalculator(max_calls=args.max_calls, max_cost=args.max_cost)
    agent = ReActAgent(llm_client=llm_client, budget_enforcer=budget)
    result = agent.run(args.task)

    print(json.dumps(result.model_dump(), indent=2, default=str))
    print(f"\n--- STATUS: {result.status} ---", file=sys.stderr)
    print(result.final_budget.render(), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
