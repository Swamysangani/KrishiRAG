from __future__ import annotations

import logging
from typing import Literal
from langgraph.graph import StateGraph, END

from app.graph.state import GraphState
from app.nodes.query_analysis import query_analysis_node
from app.nodes.router import router_node
from app.nodes.retrieval import retrieval_node
from app.nodes.graders import retrieval_grader_node
from app.nodes.rewrite import query_rewrite_node
from app.nodes.web_search import web_search_node
from app.nodes.generator import generator_node

logger = logging.getLogger("krishi.graph.builder")


def route_after_query_analysis(state: GraphState) -> Literal["generator", "router"]:
    route = state.get("route")
    if route in ["chitchat", "clarify"]:
        return "generator"
    return "router"


def route_after_router(state: GraphState) -> Literal["generator", "web_search", "retrieval"]:
    route = state.get("route", "rag")
    missing_kb = state.get("missing_kb_crop_or_scheme", False)

    if route in ["chitchat", "clarify", "tool_only"]:
        return "generator"
    if route == "web_fallback":
        return "web_search"
    if missing_kb:
        return "generator"
    return "retrieval"


def route_after_grader(state: GraphState) -> Literal["generator", "query_rewrite", "web_search"]:
    grade = state.get("retrieval_grade", "relevant")
    retry_count = state.get("retry_count", 0)
    missing_kb = state.get("missing_kb_crop_or_scheme", False)

    if missing_kb:
        return "generator"
    if grade == "relevant":
        return "generator"
    if retry_count < 2:
        return "query_rewrite"
    return "web_search"


def build_farmer_advisor_graph() -> StateGraph:
    """
    Constructs and compiles the Adaptive RAG LangGraph for KrishiRAG.
    """
    workflow = StateGraph(GraphState)

    # 1. Add Nodes
    workflow.add_node("query_analysis", query_analysis_node)
    workflow.add_node("router", router_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("retrieval_grader", retrieval_grader_node)
    workflow.add_node("query_rewrite", query_rewrite_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generator", generator_node)

    # 2. Add Edges & Conditional Routing
    workflow.set_entry_point("query_analysis")

    workflow.add_conditional_edges(
        "query_analysis",
        route_after_query_analysis,
        {
            "generator": "generator",
            "router": "router",
        },
    )

    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "generator": "generator",
            "web_search": "web_search",
            "retrieval": "retrieval",
        },
    )

    workflow.add_edge("retrieval", "retrieval_grader")

    workflow.add_conditional_edges(
        "retrieval_grader",
        route_after_grader,
        {
            "generator": "generator",
            "query_rewrite": "query_rewrite",
            "web_search": "web_search",
        },
    )

    # Rewrite loops back to retrieval
    workflow.add_edge("query_rewrite", "retrieval")

    # Web search proceeds to generation
    workflow.add_edge("web_search", "generator")

    # Generator terminates the graph
    workflow.add_edge("generator", END)

    app = workflow.compile()
    return app
