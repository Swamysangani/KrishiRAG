from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from app.graph.state import GraphState
from app.llm.client import get_llm_client

logger = logging.getLogger("krishi.nodes.router")


class RouterDecision(BaseModel):
    route: str = Field(
        description="Selected route: 'chitchat', 'tool_only', 'rag', 'web_fallback', or 'clarify'"
    )
    clarification_question: Optional[str] = Field(
        None, description="Clarification question if route is clarify"
    )
    reasoning: str = Field(description="Brief explanation of the routing choice")


def router_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 2: Router
    Decides between:
    - 'chitchat': Greetings, polite pleasantries, off-topic
    - 'clarify': Crop-dependent problem where crop is missing
    - 'tool_only': Weather or real-time mandi price lookup
    - 'rag': In-domain farming/crop/scheme questions
    - 'web_fallback': General fallback
    """
    logs = list(state.get("trace_logs", []))
    problem_type = state.get("problem_type", "")
    crop = state.get("crop")
    scheme = state.get("scheme")
    route = state.get("route")
    lang = state.get("language", "en")
    user_query = state.get("user_query", "")

    # If query_analysis already flagged chitchat or off-topic
    if route == "chitchat" or problem_type in ["greeting", "off_topic"]:
        logs.append(f"[router] Routing to 'chitchat' (problem_type={problem_type})")
        return {"route": "chitchat", "trace_logs": logs}

    # Tool-only check (weather, live prices)
    if problem_type in ["weather", "price"]:
        logs.append(f"[router] Routing to 'tool_only' (problem_type={problem_type})")
        return {"route": "tool_only", "trace_logs": logs}

    # Clarification check: if problem is crop-specific (disease, pest, fertilizer, sowing) but crop is missing and no scheme
    if not crop and not scheme and problem_type in ["disease", "pest", "fertilizer", "sowing", "weeds"]:
        logs.append("[router] Missing crop for crop-specific inquiry. Routing to 'clarify'.")
        if lang == "pa":
            q = "ਤੁਸੀਂ ਕਿਸ ਫ਼ਸਲ ਬਾਰੇ ਪੁੱਛ ਰਹੇ ਹੋ? (ਜਿਵੇਂ ਕਿ ਕਣਕ, ਸਰ੍ਹੋਂ, ਆਦਿ)"
        elif lang == "hi":
            q = "आप किस फसल के बारे में पूछ रहे हैं? (जैसे गेहूं, सरसों, आदि)"
        else:
            q = "Which crop are you inquiring about? (e.g., wheat, mustard, etc.)"

        return {
            "route": "clarify",
            "clarification_question": q,
            "generation": q,
            "trace_logs": logs,
        }

    # Standard agricultural/scheme question
    logs.append(f"[router] Routing to 'rag' (crop={crop}, scheme={scheme})")
    return {"route": "rag", "trace_logs": logs}
