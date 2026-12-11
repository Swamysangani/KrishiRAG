from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.graph.builder import build_farmer_advisor_graph
from app.graph.state import GraphState


def run_demo():
    print("=" * 80)
    print("KrishiRAG Milestone 3 - LangGraph Adaptive RAG Execution Traces")
    print("=" * 80)

    graph = build_farmer_advisor_graph()

    queries = [
        ("Punjabi Yellow Rust", "ਕਣਕ ਵਿੱਚ ਪੀਲੀ ਕੁੰਗੀ ਦਾ ਇਲਾਜ ਦੱਸੋ"),
        ("Hindi Wheat Sowing", "पंजाब में गेहूं की बुवाई का समय क्या है?"),
        ("Rice Question (Not in KB)", "धान की रोपाई कब करें?"),
        ("PM-KISAN Eligibility (Not in KB)", "PM-KISAN scheme eligibility"),
        ("Greeting / Chitchat", "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ ਜੀ"),
        ("Off-Topic Question", "How to apply for passport online?"),
    ]

    for title, q in queries:
        print("\n" + "#" * 80)
        print(f"DEMO TRACE: {title}")
        print(f"User Query: {q}")
        print("#" * 80)

        initial_state: GraphState = {
            "user_query": q,
            "trace_logs": [],
        }

        result = graph.invoke(initial_state)

        print("\n--- 1. QUERY ANALYSIS & ROUTING ---")
        print(f"Detected Language       : {result.get('language')}")
        print(f"English Query           : {result.get('english_query')}")
        print(f"Extracted Crop          : {result.get('crop')}")
        print(f"Extracted Season        : {result.get('season')}")
        print(f"Extracted Scheme        : {result.get('scheme')}")
        print(f"Problem Type            : {result.get('problem_type')}")
        print(f"Missing from KB         : {result.get('missing_kb_crop_or_scheme')}")
        print(f"Selected Route          : {result.get('route')}")

        print("\n--- 2. RETRIEVAL & CITATIONS ---")
        chunks = result.get("chunks", [])
        citations = result.get("citations", [])
        if not chunks:
            print("Retrieved Chunks        : 0 chunks (KB empty or out-of-KB target)")
        else:
            print(f"Retrieved Chunks Count  : {len(chunks)}")
            for idx, c in enumerate(chunks, 1):
                meta = c.get("metadata", {})
                doc_title = meta.get("title", meta.get("filename", "Doc"))
                page_disp = meta.get("page_display", f"Page {meta.get('page_number', 1)}")
                score = c.get("rerank_score", 0.0)
                print(f"  Hit {idx}: [{doc_title}, {page_disp}] (Cross-Encoder Score: {score:.4f})")

        if citations:
            print(f"Citations               : {', '.join(citations)}")

        print("\n--- 3. GUARDS & GENERATION ---")
        print(f"Dose Guard Passed       : {result.get('dose_guard_passed')}")
        print(f"Dose Guard Attempts     : {result.get('dose_guard_attempt', 0)}")
        print("\nFINAL ADVISORY ANSWER:")
        print("-" * 50)
        print(result.get("generation", "").strip())
        print("-" * 50)

        print("\n--- 4. FULL EXECUTION TRACE LOGS ---")
        for log in result.get("trace_logs", []):
            print(f"  {log}")

    print("\n" + "=" * 80)
    print("Demo execution finished.")
    print("=" * 80)


if __name__ == "__main__":
    run_demo()
