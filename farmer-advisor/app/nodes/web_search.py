from __future__ import annotations

import logging
from typing import Any, Dict, List
import yaml
from pathlib import Path
from duckduckgo_search import DDGS

from app.config import settings
from app.graph.state import GraphState

logger = logging.getLogger("krishi.nodes.web_search")


def load_trusted_domains() -> List[str]:
    cfg_path = Path(__file__).resolve().parent.parent.parent / "config" / "trusted_domains.yaml"
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
                return data.get("trusted_domains", [])
        except Exception as e:
            logger.warning(f"Failed to load trusted_domains.yaml: {e}")
    return ["pau.edu", "icar.org.in", "gov.in"]


TRUSTED_DOMAINS = load_trusted_domains()


def web_search_node(state: GraphState) -> Dict[str, Any]:
    """
    Node 6: Web Search Fallback
    DuckDuckGo search restricted strictly to trusted agricultural domains.
    Results are explicitly labelled as [Web Source: <domain>].
    HARD RULE: Web results are NEVER used for pesticide doses.
    """
    logs = list(state.get("trace_logs", []))
    query = state.get("english_query", state.get("user_query", ""))
    problem_type = state.get("problem_type", "")
    crop = state.get("crop", "")

    logs.append(f"[web_search] Executing fallback web search for: '{query}'")

    # Hard safety check: pesticide doses
    is_pesticide_query = (
        problem_type in ["disease", "pest", "weeds"]
        or "spray" in query.lower()
        or "dose" in query.lower()
        or "fungicide" in query.lower()
        or "insecticide" in query.lower()
    )

    if is_pesticide_query:
        msg = (
            "[Safety Guard] Web search results are strictly prohibited for chemical pesticide or fungicide dosage. "
            "Authentic dosage must be obtained directly from PAU/ICAR package of practices or KVK experts."
        )
        logs.append(f"[web_search] {msg}")
        return {
            "web_search_results": msg,
            "citations": ["[Web Fallback: Restricted for chemical dosage]"],
            "trace_logs": logs,
        }

    formatted_results = []
    web_citations = []

    try:
        with DDGS() as ddgs:
            # Query with trusted keywords
            search_query = f"{query} pau.edu icar.gov.in"
            results = list(ddgs.text(search_query, max_results=8))
            for r in results:
                url = r.get("href", "")
                title = r.get("title", "")
                body = r.get("body", "")
                # Extract domain
                domain = url.split("/")[2] if "/" in url else url

                # Strict domain whitelist validation
                is_trusted = any(td in domain.lower() for td in TRUSTED_DOMAINS)
                if not is_trusted:
                    continue

                source_label = f"[Web Source: {domain}]"
                formatted_results.append(f"{source_label} {title}\n{body}\nURL: {url}")
                if source_label not in web_citations:
                    web_citations.append(source_label)
                if len(formatted_results) >= 3:
                    break

        combined_web = "\n\n".join(formatted_results) if formatted_results else "No verified web results found on trusted domains."
        logs.append(f"[web_search] Retrieved {len(formatted_results)} results strictly from trusted domains.")
    except Exception as e:
        logger.warning(f"DuckDuckGo search encountered an error: {e}")
        combined_web = "Web search currently unavailable. Please contact your nearest KVK or PAU helpline."
        logs.append(f"[web_search] Failed: {e}")

    return {
        "web_search_results": combined_web,
        "citations": web_citations,
        "trace_logs": logs,
    }
