from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.graph.builder import build_farmer_advisor_graph
from app.graph.state import GraphState


def run_rewrite_and_web_demos():
    print("=" * 80)
    print("DEMONSTRATION OF QUERY REWRITE LOOP & WEB SEARCH FALLBACK")
    print("=" * 80)

    graph = build_farmer_advisor_graph()

    # 1. Query that triggers rewrite loop:
    # A vague query for a supported crop ("wheat") where initial phrasing is ambiguous
    # We can observe the retry_count incrementing and the rewrite log.
    print("\n" + "#" * 80)
    print("DEMO TRACE 1: REWRITE LOOP RUNNING")
    print("User Query: 'wheat plant pale look solution'")
    print("#" * 80)

    state1: GraphState = {
        "user_query": "wheat plant pale look solution",
        "trace_logs": [],
        "retry_count": 0,
    }
    res1 = graph.invoke(state1)

    print("\nRewrite Trace Logs:")
    for log in res1.get("trace_logs", []):
        if "[rewrite]" in log or "[grader]" in log or "[retrieval]" in log:
            print(f"  {log}")
    print(f"\nTotal Retry Count: {res1.get('retry_count')}")
    print(f"Final Retrieval Grade: {res1.get('retrieval_grade')}")
    print(f"Answer excerpt: {res1.get('generation', '')[:250]}...")

    # 2. Query that triggers Web Fallback:
    # Scheme query routed to web or after retries: e.g. "Agriculture Infrastructure Fund subsidy guidelines"
    print("\n" + "#" * 80)
    print("DEMO TRACE 2: WEB SEARCH FALLBACK RUNNING (TRUSTED DOMAINS ONLY)")
    print("User Query: 'Agriculture Infrastructure Fund interest subvention rate'")
    print("#" * 80)

    state2: GraphState = {
        "user_query": "Agriculture Infrastructure Fund interest subvention rate",
        "trace_logs": [],
        "route": "web_fallback",  # direct routing to web fallback or via grader
        "english_query": "Agriculture Infrastructure Fund interest subvention rate",
        "problem_type": "scheme",
        "language": "en",
    }
    # Invoke from router or web_search node directly
    from app.nodes.web_search import web_search_node
    from app.nodes.generator import generator_node
    web_res = web_search_node(state2)
    state2.update(web_res)
    gen_res = generator_node(state2)
    state2.update(gen_res)

    print("\nWeb Search Trace Logs:")
    for log in state2.get("trace_logs", []):
        if "[web_search]" in log or "[Safety Guard]" in log:
            print(f"  {log}")

    print("\nWeb Results Snippet (Labeled with Source Domain):")
    print(state2.get("web_search_results", "")[:350])

    print("\nPesticide Guard Check on Web Search:")
    pest_state: GraphState = {
        "user_query": "Caviet 25 WG chemical dose per acre",
        "english_query": "Caviet 25 WG chemical dose per acre",
        "problem_type": "disease",
        "trace_logs": [],
    }
    pest_res = web_search_node(pest_state)
    print(f"Pesticide Web Guard: {pest_res.get('web_search_results')}")


if __name__ == "__main__":
    run_rewrite_and_web_demos()
