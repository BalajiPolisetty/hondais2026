# Import libraries
import os
import json
import re
import time
import urllib.request
import urllib.error

import dash
import numpy as np
import pandas as pd
from dash import ALL, ctx, dcc, html, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from databricks.sdk import WorkspaceClient

from editor_modal import (
    build_editor_content,
    build_editor_modal,
    build_score_breakdown,
    format_facility_value,
    load_specialty_options,
    normalize_field_input,
)

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], suppress_callback_exceptions=True)
app.title = "Facility Quality Command Center"

FACILITIES_TABLE = "healthcare.virtue_foundation_dataset.facilities"
WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID", "fa484ea36eb7e3be")
DATA_SOURCE_LABEL = "Databricks SQL Warehouse"
QUERY_WAIT_TIMEOUT = os.environ.get("DATABRICKS_QUERY_WAIT_TIMEOUT", os.environ.get("DATABRICKS_QUERY_WAIT_TIMEOUT", "50s"))
MODEL_ENDPOINT_NAME = os.environ.get("MODEL_ENDPOINT_NAME", "mas-1404d73c-endpoint")
GENIE_MCP_ENDPOINT = os.environ.get(
    "GENIE_MCP_ENDPOINT",
    "https://dbc-7069c1fb-09b4.cloud.databricks.com/api/2.0/mcp/genie/01f168d8d50e129481d74576cb9ac07c",
)
VSE_DISTANCE_THRESHOLD = float(os.environ.get("VSE_DISTANCE_THRESHOLD", "0.6"))
GRADE_COLOR_MAP = {
    "A - Excellent": "#12B76A",
    "B - Good": "#32D3A5",
    "C - Fair": "#FDB022",
    "D - Poor": "#F79009",
    "F - Very Poor": "#F04438",
}

def style_figure(fig, title: str):
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Avenir Next, Segoe UI, sans-serif", "color": "#344054"},
        margin={"l": 24, "r": 24, "t": 76, "b": 24},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.04,
            "xanchor": "left",
            "x": 0,
        },
        hoverlabel={"bgcolor": "#101828", "font_color": "#ffffff"},
    )
    return fig


def get_facility_record(facility_id: str | None) -> dict | None:
    if not facility_id:
        return None
    facility_rows = scored_facilities.loc[scored_facilities["unique_id"] == facility_id]
    if facility_rows.empty:
        return None
    return facility_rows.iloc[0].to_dict()


def retrieve_from_vse(query_text: str) -> list[dict]:
    """Query VSE index for semantic context. Keep only results with distance_score > 0.6."""
    try:
        w = WorkspaceClient()
        index_name = "healthcare.vector_search.facilities_semantic_index"
        results = w.vector_search_indexes.query_index(
            index_name=index_name,
            query_text=query_text,
            num_results=15,
        )
        
        qualified = []
        if results and hasattr(results, 'result') and results.result:
            for row in results.result.get('data_array', []):
                if isinstance(row, (list, tuple)):
                    item = dict(zip(['facility_key', 'name', 'organization_type', 'address_city', 
                                     'address_stateOrRegion', 'source_urls', 'semantic_text', 'distance_score'], row))
                else:
                    item = row
                
                try:
                    score = float(item.get('distance_score', 0))
                    if score > 0.6:  # Retrieve only distance_score > 0.6
                        qualified.append(item)
                except (TypeError, ValueError):
                    pass
        
        return qualified[:15]
    except Exception:
        return []


def score_record(record: dict) -> dict:
    """Score a single facility record dict, returning the same dict with score fields updated."""
    def _val(f):
        v = record.get(f)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return None
        s = str(v).strip()
        return None if s in {"", "[]", "null", "None"} else s

    def _vlen(f):
        v = _val(f)
        return len(v) if v else 0

    def _num(f):
        try:
            v = float(record.get(f))
            return None if np.isnan(v) else v
        except (TypeError, ValueError):
            return None

    s = {}
    l = _vlen("specialties")
    s["specialties_score"] = (20. if l > 1000 else 15. if l > 500 else 10. if l > 100 else 5.) if _val("specialties") else 0.
    l = _vlen("procedure")
    s["procedure_score"] = (15. if l > 1000 else 11. if l > 500 else 7. if l > 100 else 3.) if _val("procedure") else 0.
    l = _vlen("equipment")
    s["equipment_score"] = (13. if l > 500 else 9. if l > 200 else 5. if l > 50 else 2.) if _val("equipment") else 0.
    l = _vlen("capability")
    s["capability_score"] = (12. if l > 1000 else 9. if l > 500 else 5. if l > 100 else 2.) if _val("capability") else 0.
    s["facility_type_score"] = 10. if _val("facilityTypeId") else 0.
    cap = _num("capacity")
    s["capacity_score"] = (6. if cap >= 500 else 4.5 if cap >= 100 else 3. if cap >= 20 else 1.5) if cap is not None else 0.
    doc = _num("numberDoctors")
    s["doctors_score"] = (4. if doc >= 50 else 3. if doc >= 20 else 2. if doc >= 5 else 1.) if doc is not None else 0.
    lat, lon = _num("latitude"), _num("longitude")
    s["coordinates_score"] = 6. if (lat is not None and lon is not None) else 0.
    s["address_score"] = (2.5 if _val("address_city") else 0.) + (2.5 if _val("address_stateOrRegion") else 0.)
    s["phone_score"] = 4. if _val("phone_numbers") else 0.
    total = sum(s.values())
    s["total_quality_score"] = total
    s["quality_grade"] = ("A - Excellent" if total >= 85 else "B - Good" if total >= 70
                          else "C - Fair" if total >= 50 else "D - Poor" if total >= 30 else "F - Very Poor")
    return {**record, **s}


def build_recommendation_prompt(record: dict, vse_results: list[dict]) -> str:
    facility_context = {
        "name": record.get("name"),
        "city": record.get("address_city"),
        "state": record.get("address_stateOrRegion"),
        "quality_score": record.get("total_quality_score"),
        "quality_grade": record.get("quality_grade"),
        "specialties": record.get("specialties"),
        "equipment": record.get("equipment"),
        "capacity": record.get("capacity"),
        "doctors": record.get("numberDoctors"),
    }

    # Build VSE context if available
    vse_context = ""
    if len(vse_results) >= 3:
        vse_text = "Semantic context (top matches from VSE index):\n"
        for i, result in enumerate(vse_results[:5], 1):
            name = result.get("name", "Unknown")
            city = result.get("address_city", "")
            score = result.get("distance_score", 0)
            vse_text += f"{i}. {name} ({city}) - confidence: {score:.2f}\n"
        vse_context = f"\n{vse_text}\n"
    else:
        vse_context = "\n[Low confidence: insufficient semantic context from VSE index]\n"

    return (
        "You are a healthcare facility recommendation supervisor.\n"
        "Mandatory flow: (1) First retrieve associated semantic text from VSE index healthcare.vector_search.facilities_semantic_index; "
        "(2) pass only matches with distance > 0.6 into Genie context; "
        "(3) if no qualifying VSE context exists, return a concise fallback using provided facility context and clearly state low-confidence.\n"
        "Never skip retrieval-first behavior. Do not return chain-of-thought.\n\n"
        "Output strictly as compact JSON with keys: answer, recommendations, suggestions, evidence, proof_links.\n"
        "- answer: concise executive summary (2-3 sentences).\n"
        "- recommendations: array of concise action items.\n"
        "- suggestions:Surface contradictions, suspicious claims, sparse fields, and high-leverage records for human review.\n"
        "- evidence: array of short supporting bullets grounded in VSE and facility fields.\n"
        "- proof_links: array of URLs supporting claims.\n\n"
        f"Facility payload:\n"
        f"{json.dumps(facility_context, indent=2)}"
        f"{vse_context}"
    )


def build_genie_chat_prompt(question: str, chat_history: list[dict] | None) -> str:
    history = chat_history or []
    recent_turns = history[-6:]
    history_lines = []
    for turn in recent_turns:
        role = str(turn.get("role", "assistant")).strip().lower()
        text = str(turn.get("text", "")).strip()
        if not text:
            continue
        speaker = "User" if role == "user" else "Assistant"
        history_lines.append(f"{speaker}: {text}")

    history_text = "\n".join(history_lines) if history_lines else "No prior context"

    return (
        "You are Genie, a concise healthcare data-readiness assistant for facility operations. "
        "Answer clearly and directly in plain text (no markdown table unless explicitly requested). "
        "Always include a short 'Recommendations' section with 3-5 actionable bullet points when relevant.\n\n"
        f"Recent chat context:\n{history_text}\n\n"
        f"User question:\n{question}"
    )


def _format_genie_answer(answer: str) -> str:
    text = _clean_chat_markdown(str(answer or "").strip())
    if not text:
        return "I could not generate a response."

    lower = text.lower()
    has_recommendations = "recommendations" in lower

    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    quick_recs = []
    for s in sentences:
        if len(quick_recs) >= 3:
            break
        if len(s) > 24:
            quick_recs.append(f"- {s}.")

    if not quick_recs:
        quick_recs = [
            "- Fill high-impact missing fields first (specialties, procedures, equipment).",
            "- Validate contact and location data for operational usability.",
            "- Re-score records after updates and repeat gap review.",
        ]

    follow_ups = [
        "1. Which 3 fields should we update first for fastest score gain?",
        "2. Which facilities should be triaged this week?",
        "3. Show the highest-impact readiness gaps by category.",
    ]

    body = text if has_recommendations else f"{text}\n\nRecommendations:\n" + "\n".join(quick_recs)
    return body + "\n\nTry Next Questions:\n" + "\n".join(follow_ups)


def _clean_chat_markdown(text: str) -> str:
    cleaned = str(text or "")
    cleaned = cleaned.replace("```", "")
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    return cleaned.strip()


def _next_genie_questions(history: list[dict] | None) -> list[str]:
    turns = list(history or [])
    if not turns:
        return [
            "What should I improve first for facility readiness?",
            "Which facilities need immediate data cleanup?",
            "Show top readiness gaps by score impact.",
            "What quick wins can raise our average score?",
        ]

    last_user = ""
    for turn in reversed(turns):
        if turn.get("role") == "user":
            last_user = str(turn.get("text", "")).lower()
            break

    if "score" in last_user or "grade" in last_user:
        return [
            "Show facilities closest to moving from D to C.",
            "What data gaps are most common in F-grade facilities?",
            "Prioritize fixes by total point gain.",
            "Which fields are easiest to complete this sprint?",
        ]

    return [
        "Summarize top risks in the current dataset.",
        "Recommend next 5 actions for data readiness.",
        "Which facilities should we triage first?",
        "How can we improve quality scores this week?",
    ]


def _invoke_model_stream_text(prompt: str, timeout_seconds: int = 90) -> str:
    # Prefer an explicit token when provided; otherwise fall back to runtime credentials.
    host = os.environ.get("DATABRICKS_HOST", "").rstrip("/")
    if host and not host.startswith("http"):
        host = "https://" + host
    token = (
        os.environ.get("DATABRICKS_PAT_TOKEN", "")
        or os.environ.get("DATABRICKS_TOKEN", "")
    )
    if not token:
        try:
            w = WorkspaceClient()
            host = host or str(w.config.host or "").rstrip("/")
            if host and not host.startswith("http"):
                host = "https://" + host
            sdk_auth = dict(w.config.authenticate())
            token = sdk_auth.get("Authorization", "").replace("Bearer ", "")
        except Exception:
            pass

    if not host:
        raise RuntimeError("DATABRICKS_HOST not configured")

    payload = {
        "input": [{"role": "user", "content": prompt}],
        "stream": True,
        "databricks_options": {"return_trace": False, "long_task": False},
    }

    def _invoke_stream(base_url: str, request_headers: dict, p: dict) -> str:
        endpoint_url = f"{base_url}/serving-endpoints/{MODEL_ENDPOINT_NAME}/invocations"
        req = urllib.request.Request(
            url=endpoint_url,
            data=json.dumps(p).encode("utf-8"),
            headers=request_headers,
            method="POST",
        )

        text_parts: list[str] = []
        saw_delta = False
        try:
            response = urllib.request.urlopen(req, timeout=timeout_seconds)
        except Exception as e:
            import traceback
            raise Exception(f"Endpoint call failed to {endpoint_url}: {type(e).__name__}: {str(e)}\n{traceback.format_exc()}")
        
        with response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_text = line[5:].strip()
                if not data_text:
                    continue
                try:
                    evt = json.loads(data_text)
                except json.JSONDecodeError:
                    continue
                evt_type = evt.get("type", "")
                if evt_type == "response.output_text.delta":
                    delta = evt.get("delta")
                    if delta:
                        saw_delta = True
                        text_parts.append(str(delta))
                elif evt_type == "response.output_item.done":
                    if saw_delta:
                        continue
                    item = evt.get("item") if isinstance(evt.get("item"), dict) else {}
                    content = item.get("content") if isinstance(item.get("content"), list) else []
                    for block in content:
                        if isinstance(block, dict):
                            text = block.get("text")
                            if text:
                                text_parts.append(str(text))
        return "".join(text_parts).strip()

    # Try with explicit token from env, then fall back to SDK headers
    auth_headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    return _invoke_stream(host, auth_headers, payload)


def _extract_model_content(payload: dict) -> str:
    if not isinstance(payload, dict):
        return ""

    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict):
                content = item.get("content")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict):
                            text = block.get("text") or block.get("value")
                            if text:
                                return str(text)

    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    text = block.get("text") or block.get("value")
                    if text:
                        return str(text)

    outputs = payload.get("outputs")
    if isinstance(outputs, list):
        for item in outputs:
            if isinstance(item, str) and item.strip():
                return item
            if isinstance(item, dict):
                for key in ("text", "answer", "content", "output", "response"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        return value

    predictions = payload.get("predictions")
    if isinstance(predictions, list):
        for item in predictions:
            if isinstance(item, str) and item.strip():
                return item
            if isinstance(item, dict):
                for key in ("text", "answer", "content", "output", "response"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        return value

    for key in ("response", "text", "answer"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value

    return ""


def _extract_text_from_any(payload) -> str:
    if payload is None:
        return ""

    if isinstance(payload, str):
        return payload.strip()

    if isinstance(payload, (int, float, bool)):
        return str(payload)

    if isinstance(payload, dict):
        direct = _extract_model_content(payload)
        if direct:
            return direct

        for key in ("answer", "response", "text", "message", "content", "result", "output"):
            value = payload.get(key)
            extracted = _extract_text_from_any(value)
            if extracted:
                return extracted

        for value in payload.values():
            extracted = _extract_text_from_any(value)
            if extracted:
                return extracted
        return ""

    if isinstance(payload, (list, tuple)):
        for item in payload:
            extracted = _extract_text_from_any(item)
            if extracted:
                return extracted
        return ""

    return ""


def _invoke_genie_mcp(question: str, chat_history: list[dict] | None) -> str:
    endpoint = str(GENIE_MCP_ENDPOINT or "").strip()
    if not endpoint:
        return ""

    token = os.environ.get("DATABRICKS_TOKEN", "") or os.environ.get("DATABRICKS_PAT_TOKEN", "")
    if not token:
        # Use the SDK/app service principal token
        try:
            w = WorkspaceClient()
            sdk_auth = dict(w.config.authenticate())
            token = sdk_auth.get("Authorization", "").replace("Bearer ", "")
        except Exception:
            pass
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    endpoint_timeout = int(os.environ.get("GENIE_MCP_TIMEOUT_SEC", "20"))

    def _rpc_call(method: str, params: dict, request_id: str):
        req = urllib.request.Request(
            url=endpoint,
            data=json.dumps({
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            }).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=endpoint_timeout) as response:
            body = response.read().decode("utf-8", errors="ignore").strip()
        return json.loads(body) if body else {}

    def _structured_from_response(resp: dict) -> dict:
        result = resp.get("result") if isinstance(resp, dict) else None
        if isinstance(result, dict):
            structured = result.get("structuredContent")
            if isinstance(structured, dict):
                return structured
            content = result.get("content")
            if isinstance(content, list) and content and isinstance(content[0], dict):
                text_blob = content[0].get("text")
                if isinstance(text_blob, str) and text_blob.strip().startswith("{"):
                    try:
                        parsed = json.loads(text_blob)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        pass
        return {}

    # Initialize session
    init_resp = _rpc_call(
        "initialize",
        {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "facility-quality-app", "version": "1.0"},
        },
        "init",
    )
    if isinstance(init_resp, dict) and init_resp.get("error"):
        msg = init_resp.get("error", {}).get("message", "initialize failed")
        raise RuntimeError(f"MCP Genie initialize failed: {msg}")

    # Discover tool names
    tools_resp = _rpc_call("tools/list", {}, "tools")
    if isinstance(tools_resp, dict) and tools_resp.get("error"):
        msg = tools_resp.get("error", {}).get("message", "tools/list failed")
        raise RuntimeError(f"MCP Genie tools/list failed: {msg}")

    tools = (((tools_resp or {}).get("result") or {}).get("tools") or []) if isinstance(tools_resp, dict) else []
    query_tool = ""
    poll_tool = ""
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name", ""))
        if name.startswith("query_space_"):
            query_tool = name
        elif name.startswith("poll_response_"):
            poll_tool = name

    if not query_tool:
        raise RuntimeError("MCP Genie query tool not found")

    # Ask question via tools/call
    ask_resp = _rpc_call(
        "tools/call",
        {
            "name": query_tool,
            "arguments": {"query": str(question or "").strip()},
        },
        "ask",
    )
    if isinstance(ask_resp, dict) and ask_resp.get("error"):
        msg = ask_resp.get("error", {}).get("message", "tools/call failed")
        raise RuntimeError(f"MCP Genie tools/call failed: {msg}")

    structured = _structured_from_response(ask_resp)
    status = str(structured.get("status", "")) if isinstance(structured, dict) else ""
    conversation_id = structured.get("conversationId") if isinstance(structured, dict) else None
    message_id = structured.get("messageId") if isinstance(structured, dict) else None

    # Poll until completed when needed
    deadline = time.time() + endpoint_timeout
    while status and status != "COMPLETED" and poll_tool and conversation_id and message_id and time.time() < deadline:
        time.sleep(1)
        poll_resp = _rpc_call(
            "tools/call",
            {
                "name": poll_tool,
                "arguments": {
                    "conversation_id": conversation_id,
                    "message_id": message_id,
                },
            },
            "poll",
        )
        if isinstance(poll_resp, dict) and poll_resp.get("error"):
            msg = poll_resp.get("error", {}).get("message", "poll failed")
            raise RuntimeError(f"MCP Genie poll failed: {msg}")
        structured = _structured_from_response(poll_resp)
        status = str(structured.get("status", "")) if isinstance(structured, dict) else ""

    # Extract text attachments as final answer
    if isinstance(structured, dict):
        content = structured.get("content") if isinstance(structured.get("content"), dict) else {}
        text_attachments = content.get("textAttachments") if isinstance(content, dict) else None
        if isinstance(text_attachments, list):
            usable = [str(t).strip() for t in text_attachments if str(t).strip() and "Query is still processing" not in str(t)]
            if usable:
                return "\n".join(usable)

        # Fallback extraction from structured content
        extracted = _extract_text_from_any(structured)
        if extracted and extracted != "2.0":
            return extracted

    return ""


def _normalize_recommendation_payload(text: str, source_urls) -> dict:
    default_payload = {
        "answer": "No response returned by model.",
        "recommendations": [],
        "suggestions": [],
        "evidence": [],
        "proof_links": [],
    }

    if not text:
        default_payload["proof_links"] = source_urls if isinstance(source_urls, list) else []
        return default_payload

    candidate = text.strip()
    if "```json" in candidate:
        candidate = candidate.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in candidate:
        candidate = candidate.split("```", 1)[1].split("```", 1)[0].strip()

    def _flatten_strings(value):
        flattened = []

        def _walk(item):
            if item is None:
                return
            if isinstance(item, (list, tuple, set)):
                for nested in item:
                    _walk(nested)
                return
            text_value = str(item).strip()
            if text_value:
                if text_value.startswith("[") and text_value.endswith("]"):
                    try:
                        nested = json.loads(text_value)
                        _walk(nested)
                        return
                    except json.JSONDecodeError:
                        pass
                flattened.append(text_value)

        _walk(value)
        return flattened

    def _parse_candidate_json(candidate_text: str):
        try:
            return json.loads(candidate_text)
        except json.JSONDecodeError:
            pass

        first_object = candidate_text.find("{")
        last_object = candidate_text.rfind("}")
        if first_object != -1 and last_object != -1 and last_object > first_object:
            snippet = candidate_text[first_object:last_object + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                pass

        first_array = candidate_text.find("[")
        last_array = candidate_text.rfind("]")
        if first_array != -1 and last_array != -1 and last_array > first_array:
            snippet = candidate_text[first_array:last_array + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                pass

        return None

    parsed = _parse_candidate_json(candidate)
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]

    if not isinstance(parsed, dict):
        default_payload["answer"] = candidate
        default_payload["proof_links"] = _flatten_strings(source_urls) if isinstance(source_urls, list) else []
        return default_payload

    result = {
        "answer": str(parsed.get("answer", "")).strip() or default_payload["answer"],
        "recommendations": _flatten_strings(parsed.get("recommendations")),
        "suggestions": _flatten_strings(parsed.get("suggestions")),
        "evidence": _flatten_strings(parsed.get("evidence")),
        "proof_links": _flatten_strings(parsed.get("proof_links")),
    }

    if not result["proof_links"] and isinstance(source_urls, list):
        result["proof_links"] = _flatten_strings(source_urls)

    return result


def fetch_ai_recommendation(record: dict) -> dict:
    # Step 1: Retrieve VSE context
    facility_name = record.get("name", "")
    facility_city = record.get("address_city", "")
    query_text = f"{facility_name} {facility_city} healthcare facility"
    vse_results = retrieve_from_vse(query_text)
    
    # Step 2: Build prompt with VSE context
    prompt = build_recommendation_prompt(record, vse_results)
    source_urls = []
    raw_source_urls = record.get("source_urls")
    if isinstance(raw_source_urls, str) and raw_source_urls.strip():
        source_urls = [u.strip() for u in raw_source_urls.split(",") if u.strip()]
    elif isinstance(raw_source_urls, list):
        source_urls = [str(u).strip() for u in raw_source_urls if str(u).strip()]

    try:
        streamed_text = _invoke_model_stream_text(prompt)
        return _normalize_recommendation_payload(streamed_text, source_urls)
    except Exception as ex:
        import traceback
        err_trace = traceback.format_exc()
        raise RuntimeError(
            "Unable to call the model endpoint. "
            "Ensure the app has serving endpoint access (check workspace permissions). "
            f"Error: {type(ex).__name__}: {str(ex)[:400]}"
        ) from ex


def fetch_genie_chat_answer(question: str, chat_history: list[dict] | None) -> str:
    local_mode, _ = should_load_databricks_data()
    if not local_mode:
        return (
            "Quick local response: prioritize missing core fields, then re-score to verify improvement. "
            "Use this local mode for UI testing; deploy/runtime mode will call the live model endpoint."
        )

    # Genie chat should use Genie endpoint only
    try:
        response = _invoke_genie_mcp(question, chat_history)
        if response:
            return response.strip()
    except Exception:
        pass

    # Genie failed
    return (
        "Unable to reach AI endpoints. "
        "Please check endpoint configuration and try again."
    )


def _render_list(items: list[str], empty_text: str):
    if not items:
        return html.Div(empty_text, className="text-muted")
    return html.Ul([html.Li(str(item)) for item in items])


def build_recommendation_panel(payload: dict):
    proof_links = []
    raw_proof_links = payload.get("proof_links", [])
    if isinstance(raw_proof_links, (list, tuple, set)):
        for item in raw_proof_links:
            if isinstance(item, (list, tuple, set)):
                for nested in item:
                    text = str(nested).strip()
                    if text.startswith("http"):
                        proof_links.append(text)
            else:
                text = str(item).strip()
                if text.startswith("http"):
                    proof_links.append(text)
    return dbc.Card(
        [
            dbc.CardHeader(html.H5("AI Recommendation", className="mb-0")),
            dbc.CardBody(
                [
                    html.H6("Answer", className="fw-semibold"),
                    html.P(payload.get("answer", "No answer generated.")),
                    html.H6("Recommendations", className="fw-semibold mt-3"),
                    _render_list(payload.get("recommendations", []), "No recommendations generated."),
                    html.H6("Suggestions", className="fw-semibold mt-3"),
                    _render_list(payload.get("suggestions", []), "No suggestions generated."),
                    html.H6("Evidence", className="fw-semibold mt-3"),
                    _render_list(payload.get("evidence", []), "No evidence returned."),
                    html.H6("Proof Links", className="fw-semibold mt-3"),
                    html.Div(
                        [
                            html.Div(
                                html.A(link, href=link, target="_blank", rel="noopener noreferrer")
                            )
                            for link in proof_links
                        ]
                        if proof_links
                        else html.Div("No proof links returned.", className="text-muted")
                    ),
                ]
            ),
        ],
        className="modal-panel border-0 mt-3",
    )


def build_genie_chat_widget():
    return html.Div(
        className="genie-overlay-root",
        children=[
            dbc.Button(
                "Genie Chat",
                id="genie-chat-open",
                className="genie-launch-btn",
                n_clicks=0,
            ),
            html.Div(
                id="genie-chat-overlay",
                className="genie-chat-overlay genie-hidden",
                children=[
                    html.Div(
                        className="genie-chat-panel",
                        children=[
                            html.Div(
                                className="genie-chat-header",
                                children=[
                                    html.Div("Genie Assistant", className="genie-chat-title"),
                                    dbc.Button("Close", id="genie-chat-close", size="sm", className="genie-chat-toggle", n_clicks=0),
                                ],
                            ),
                            html.Div(id="genie-chat-messages", className="genie-chat-messages"),
                            html.Div(
                                id="genie-chat-suggestions",
                                className="genie-chat-suggestions",
                                children=[
                                    dbc.Button(
                                        text,
                                        id=f"genie-suggestion-{idx}",
                                        className="genie-suggestion-chip",
                                        color="light",
                                        n_clicks=0,
                                    )
                                    for idx, text in enumerate(_next_genie_questions(None))
                                ],
                            ),
                            html.Div(
                                className="genie-chat-input-row",
                                children=[
                                    dcc.Input(
                                        id="genie-chat-input",
                                        type="text",
                                        placeholder="Ask Genie a question...",
                                        className="genie-chat-input",
                                        debounce=False,
                                    ),
                                    dbc.Button("Send", id="genie-chat-send", color="primary", className="genie-chat-send", n_clicks=0),
                                ],
                            ),
                        ],
                    )
                ],
            ),
        ],
    )


def run_query(sql_text: str) -> pd.DataFrame:
    """Execute SQL via Databricks Statement Execution API and return a DataFrame."""
    from databricks.sdk.service.sql import Disposition, StatementState

    w = WorkspaceClient()
    response = w.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID,
        statement=sql_text,
        wait_timeout=QUERY_WAIT_TIMEOUT,
        disposition=Disposition.INLINE,
    )
    if response.status.state != StatementState.SUCCEEDED:
        msg = (response.status.error.message if response.status.error else str(response.status.state))
        raise RuntimeError(f"Query failed: {msg}")

    if not response.manifest or not response.manifest.schema:
        return pd.DataFrame()

    cols = [c.name for c in response.manifest.schema.columns]
    all_rows: list = []

    if response.result and response.result.data_array:
        all_rows.extend(response.result.data_array)

    total_chunks = response.manifest.total_chunk_count or 1
    for chunk_idx in range(1, total_chunks):
        chunk = w.statement_execution.get_statement_result_chunk_n(
            statement_id=response.statement_id,
            chunk_index=chunk_idx,
        )
        if chunk.data_array:
            all_rows.extend(chunk.data_array)

    return pd.DataFrame(all_rows, columns=cols)


def _create_local_sample_facilities_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "unique_id": "f-001", "name": "Northside Medical Center",
            "specialties": "[cardiology,oncology,pediatrics]",
            "procedure": "[MRI,CT,surgery]", "equipment": "[MRI,CT,ICU,lab]",
            "capability": "[trauma,telehealth,emergency]", "facilityTypeId": "hospital",
            "capacity": "320", "numberDoctors": "45",
            "latitude": 41.8781, "longitude": -87.6298,
            "address_city": "Chicago", "address_stateOrRegion": "IL",
            "phone_numbers": "[3125551000]",
        },
        {
            "unique_id": "f-002", "name": "Lakeside Clinic",
            "specialties": "[family medicine]", "procedure": "[xray]",
            "equipment": "[xray,ultrasound]", "capability": "[outpatient]",
            "facilityTypeId": "clinic", "capacity": "25", "numberDoctors": "8",
            "latitude": 43.0389, "longitude": -87.9065,
            "address_city": "Milwaukee", "address_stateOrRegion": "WI",
            "phone_numbers": "[4145552000]",
        },
        {
            "unique_id": "f-003", "name": "Valley Health Outpost",
            "specialties": None, "procedure": None, "equipment": "[]",
            "capability": "[]", "facilityTypeId": None,
            "capacity": None, "numberDoctors": None,
            "latitude": None, "longitude": None,
            "address_city": "Springfield", "address_stateOrRegion": "MO",
            "phone_numbers": None,
        },
    ])


def should_load_databricks_data() -> tuple[bool, str]:
    remote_override = os.environ.get("DATABRICKS_LOAD_REMOTE")
    if remote_override is not None:
        enabled = remote_override.strip().lower() in {"1", "true", "yes", "on"}
        reason = "remote load explicitly enabled" if enabled else "remote load explicitly disabled"
        return enabled, reason

    databricks_runtime_signals = (
        os.environ.get("DATABRICKS_HOST"),
        os.environ.get("DATABRICKS_TOKEN"),
        os.environ.get("DATABRICKS_CLIENT_ID"),
        os.environ.get("DATABRICKS_APP_NAME"),
    )
    if any(databricks_runtime_signals):
        return True, "Databricks runtime environment detected"

    return False, "local run defaults to sample data"


def load_facilities_df() -> pd.DataFrame:
    global DATA_SOURCE_LABEL

    should_use_databricks, reason = should_load_databricks_data()
    if not should_use_databricks:
        print(f"Skipping Databricks query: {reason}. Using sample data.")
        DATA_SOURCE_LABEL = "Local sample dataset"
        return _create_local_sample_facilities_df()

    try:
        print(f"Loading facilities from Databricks table: {FACILITIES_TABLE}")
        DATA_SOURCE_LABEL = "Databricks SQL Warehouse"
        return run_query(f"SELECT * FROM {FACILITIES_TABLE} LIMIT 1500")
    except Exception as exc:
        print(f"Databricks table unavailable ({exc}). Using sample data.")
        DATA_SOURCE_LABEL = "Local sample dataset"
        return _create_local_sample_facilities_df()


def calculate_facility_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    def _is_valid(col: str) -> pd.Series:
        s = df[col].astype(str)
        return df[col].notna() & (s != "[]") & (s != "null") & (s != "None")

    def _text_len(col: str) -> pd.Series:
        return df[col].astype(str).str.len()

    # specialties_score (max 20)
    v, l = _is_valid("specialties"), _text_len("specialties")
    df["specialties_score"] = np.where(v, np.select([l > 1000, l > 500, l > 100], [20.0, 15.0, 10.0], 5.0), 0.0)

    # procedure_score (max 15)
    v, l = _is_valid("procedure"), _text_len("procedure")
    df["procedure_score"] = np.where(v, np.select([l > 1000, l > 500, l > 100], [15.0, 11.0, 7.0], 3.0), 0.0)

    # equipment_score (max 13)
    v, l = _is_valid("equipment"), _text_len("equipment")
    df["equipment_score"] = np.where(v, np.select([l > 500, l > 200, l > 50], [13.0, 9.0, 5.0], 2.0), 0.0)

    # capability_score (max 12)
    v, l = _is_valid("capability"), _text_len("capability")
    df["capability_score"] = np.where(v, np.select([l > 1000, l > 500, l > 100], [12.0, 9.0, 5.0], 2.0), 0.0)

    # facility_type_score (max 10)
    df["facility_type_score"] = np.where(
        df["facilityTypeId"].notna() & (df["facilityTypeId"].astype(str) != "null"), 10.0, 0.0
    )

    # capacity_score (max 6)
    cap = pd.to_numeric(df["capacity"], errors="coerce")
    df["capacity_score"] = np.where(cap.notna(), np.select([cap >= 500, cap >= 100, cap >= 20], [6.0, 4.5, 3.0], 1.5), 0.0)

    # doctors_score (max 4)
    doc = pd.to_numeric(df["numberDoctors"], errors="coerce")
    df["doctors_score"] = np.where(doc.notna(), np.select([doc >= 50, doc >= 20, doc >= 5], [4.0, 3.0, 2.0], 1.0), 0.0)

    # coordinates_score (max 6)
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    df["coordinates_score"] = np.where(lat.notna() & lon.notna(), 6.0, 0.0)

    # address_score (max 5)
    city_ok = df["address_city"].notna() & (df["address_city"].astype(str) != "null")
    state_ok = df["address_stateOrRegion"].notna() & (df["address_stateOrRegion"].astype(str) != "null")
    df["address_score"] = np.where(city_ok, 2.5, 0.0) + np.where(state_ok, 2.5, 0.0)

    # phone_score (max 4)
    df["phone_score"] = np.where(_is_valid("phone_numbers"), 4.0, 0.0)

    # total_quality_score
    score_cols = [
        "specialties_score", "procedure_score", "equipment_score", "capability_score",
        "facility_type_score", "capacity_score", "doctors_score", "coordinates_score",
        "address_score", "phone_score",
    ]
    df["total_quality_score"] = df[score_cols].sum(axis=1)

    # quality_grade
    def _grade(score):
        if score >= 85: return "A - Excellent"
        if score >= 70: return "B - Good"
        if score >= 50: return "C - Fair"
        if score >= 30: return "D - Poor"
        return "F - Very Poor"

    df["quality_grade"] = df["total_quality_score"].apply(_grade)
    return df


# Load and score facilities
facilities_df = load_facilities_df()
scored_facilities = calculate_facility_score(facilities_df)
SPECIALTY_OPTIONS = load_specialty_options(
    facilities_df,
    should_load_databricks_data()[0],
    run_query,
)

def serve_layout():
    return html.Div(
        className="app-shell",
        children=[
            dbc.Container([
            dcc.Store(id="selected-facility-id", data=None),
            dcc.Store(id="active-accordion-item", data="tier1"),
            dcc.Store(id="save-refresh-token", data=0),
            dcc.Store(id="genie-chat-history", data=[]),
            dcc.Store(id="genie-chat-pending", data={"active": False, "question": ""}),
            dcc.Store(id="genie-stream-state", data={"active": False, "full_text": "", "index": 0}),
            dcc.Interval(id="genie-stream-interval", interval=500, n_intervals=0, max_intervals=1, disabled=True),
            dbc.Row([
                dbc.Col([
                    dbc.Card(
                        dbc.CardBody([
                            html.Div([
                                html.Div([
                                    html.Span("Databricks Facility Command", className="eyebrow"),
                                    html.H1("Facility Quality Command Center", className="hero-title"),
                                    html.P(
                                        "Monitor data completeness, triage risk, and spot quality gaps across healthcare facilities with a sharper Databricks-inspired control surface.",
                                        className="hero-copy",
                                    ),
                                ]),
                                html.Div([
                                    html.Div([
                                        html.Div("Source", className="hero-stat-label"),
                                        html.P(DATA_SOURCE_LABEL, className="hero-stat-value"),
                                    ], className="hero-stat"),
                                    html.Div([
                                        html.Div("Refresh Mode", className="hero-stat-label"),
                                        html.P("On-demand scoring", className="hero-stat-value"),
                                    ], className="hero-stat"),
                                    html.Div([
                                        html.Div("Visual Theme", className="hero-stat-label"),
                                        html.P("Databricks signal", className="hero-stat-value"),
                                    ], className="hero-stat"),
                                    html.Div([
                                        html.Div("Focus", className="hero-stat-label"),
                                        html.P("Quality and readiness", className="hero-stat-value"),
                                    ], className="hero-stat"),
                                ], className="hero-stats"),
                            ], className="hero-grid")
                        ]),
                        className="hero-card border-0 mb-4",
                    )
                ], width=12)
            ]),

            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div("Total Facilities", className="metric-label"),
                            html.H2(id="total-facilities", className="metric-value metric-accent-info"),
                            html.P("Records included in the active analysis set", className="metric-caption"),
                        ])
                    ], className="metric-card border-0")
                ], lg=3, md=6, className="mb-4"),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div("Avg Quality Score", className="metric-label"),
                            html.H2(id="avg-score", className="metric-value metric-accent-warning"),
                            html.P("Aggregate readiness score across visible facilities", className="metric-caption"),
                        ])
                    ], className="metric-card border-0")
                ], lg=3, md=6, className="mb-4"),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div("Needs Attention", className="metric-label"),
                            html.H2(id="needs-attention", className="metric-value metric-accent-primary"),
                            html.P("Facilities currently graded D or F", className="metric-caption"),
                        ])
                    ], className="metric-card border-0")
                ], lg=3, md=6, className="mb-4"),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div("Grade A Facilities", className="metric-label"),
                            html.H2(id="grade-a-count", className="metric-value metric-accent-success"),
                            html.P("High-confidence records ready for downstream use", className="metric-caption"),
                        ])
                    ], className="metric-card border-0")
                ], lg=3, md=6, className="mb-4"),
            ]),

            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H3("Quality Distribution", className="panel-title")),
                        dbc.CardBody([
                            dcc.Graph(id="quality-distribution-chart", config={"displayModeBar": False})
                        ])
                    ], className="section-card border-0 h-100")
                ], lg=6, className="mb-4"),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H3("Component Score Mix", className="panel-title")),
                        dbc.CardBody([
                            dcc.Graph(id="component-scores-chart", config={"displayModeBar": False})
                        ])
                    ], className="section-card border-0 h-100")
                ], lg=6, className="mb-4"),
            ]),

            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H3("Filters", className="panel-title")),
                        dbc.CardBody([
                            html.P(
                                "Tune the view to isolate weak records, compare states, and inspect the highest-risk facilities first.",
                                className="filters-note",
                            ),
                            html.Label("Quality Grade", className="filters-label"),
                            dcc.Dropdown(
                                id="grade-filter",
                                options=[
                                    {"label": "A - Excellent", "value": "A - Excellent"},
                                    {"label": "B - Good", "value": "B - Good"},
                                    {"label": "C - Fair", "value": "C - Fair"},
                                    {"label": "D - Poor", "value": "D - Poor"},
                                    {"label": "F - Very Poor", "value": "F - Very Poor"}
                                ],
                                multi=True,
                                placeholder="Select grades...",
                                className="dash-dropdown mb-4",
                            ),
                            html.Label("State", className="filters-label"),
                            dcc.Dropdown(
                                id="state-filter",
                                multi=True,
                                placeholder="Select states...",
                                className="dash-dropdown mb-4",
                            ),
                            html.Label("Score Range", className="filters-label"),
                            dcc.RangeSlider(
                                id="score-range",
                                min=0,
                                max=100,
                                step=5,
                                value=[0, 100],
                                marks={i: str(i) for i in range(0, 101, 20)}
                            ),
                            html.Div(className="mt-4"),
                            dbc.Button(
                                "Apply Filters",
                                id="apply-filters",
                                color="primary",
                                className="w-100 btn-databricks",
                            )
                        ])
                    ], className="section-card border-0 h-100")
                ], lg=3, className="mb-4"),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H3("Facilities for Review", className="panel-title")),
                        dbc.CardBody([
                            html.Div(id="facility-table")
                        ])
                    ], className="section-card border-0 h-100")
                ], lg=9, className="mb-4"),
            ]),

            build_editor_modal()
        ], fluid=True, className="px-3 px-lg-4"),
        build_genie_chat_widget(),
    ]
)


app.layout = serve_layout


# Update metrics
@callback(
    [Output("total-facilities", "children"),
     Output("avg-score", "children"),
     Output("needs-attention", "children"),
     Output("grade-a-count", "children")],
    Input("apply-filters", "n_clicks")
)
def update_metrics(n_clicks):
    total = len(scored_facilities)
    avg_score = round(float(scored_facilities["total_quality_score"].mean()), 1)
    needs_attention = int(scored_facilities["quality_grade"].isin(["D - Poor", "F - Very Poor"]).sum())
    grade_a = int((scored_facilities["quality_grade"] == "A - Excellent").sum())
    return f"{total:,}", f"{avg_score}", f"{needs_attention:,}", f"{grade_a:,}"


# Update quality distribution chart
@callback(
    Output("quality-distribution-chart", "figure"),
    Input("apply-filters", "n_clicks")
)
def update_quality_chart(n_clicks):
    grade_order = ["A - Excellent", "B - Good", "C - Fair", "D - Poor", "F - Very Poor"]
    dist_data = scored_facilities.groupby("quality_grade", observed=True).size().reset_index(name="count")
    dist_data["quality_grade"] = pd.Categorical(dist_data["quality_grade"], categories=grade_order, ordered=True)
    dist_data = dist_data.sort_values("quality_grade")

    fig = px.pie(
        dist_data,
        values="count",
        names="quality_grade",
        hole=0.58,
        color="quality_grade",
        color_discrete_map=GRADE_COLOR_MAP,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        marker={"line": {"color": "#ffffff", "width": 3}},
        hovertemplate="%{label}<br>Facilities : %{value}<br>Share: %{percent}<extra></extra>",
    )
    fig.add_annotation(
        text="Quality<br>mix",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 18, "color": "#344054"},
    )
    return style_figure(fig, "")


# Update component scores chart
@callback(
    Output("component-scores-chart", "figure"),
    Input("apply-filters", "n_clicks")
)
def update_component_chart(n_clicks):
    grade_order = ["A - Excellent", "B - Good", "C - Fair", "D - Poor", "F - Very Poor"]
    component_data = (
        scored_facilities.groupby("quality_grade", observed=True)[
            ["specialties_score", "procedure_score", "equipment_score", "capacity_score"]
        ]
        .mean()
        .round(1)
        .reset_index()
    )
    component_data["quality_grade"] = pd.Categorical(
        component_data["quality_grade"], categories=grade_order, ordered=True
    )
    component_data = component_data.sort_values("quality_grade")

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Specialties", x=component_data["quality_grade"], y=component_data["specialties_score"], marker_color="#FF6B57"))
    fig.add_trace(go.Bar(name="Procedures", x=component_data["quality_grade"], y=component_data["procedure_score"], marker_color="#FF8D7A"))
    fig.add_trace(go.Bar(name="Equipment", x=component_data["quality_grade"], y=component_data["equipment_score"], marker_color="#FDB022"))
    fig.add_trace(go.Bar(name="Capacity", x=component_data["quality_grade"], y=component_data["capacity_score"], marker_color="#0875E1"))
    fig.update_traces(
        hovertemplate="Grade %{x}<br>%{fullData.name}: %{y}<extra></extra>",
        marker_line_width=0,
    )
    fig.update_layout(
        barmode="group",
        bargap=0.26,
        yaxis={"title": "Average points", "gridcolor": "rgba(16, 24, 40, 0.08)", "zeroline": False},
        xaxis={"title": "", "showgrid": False},
    )
    return style_figure(fig, "")


# Populate state filter options
@callback(
    Output("state-filter", "options"),
    Input("apply-filters", "n_clicks")
)
def populate_state_filter(n_clicks):
    states = sorted(
        s for s in scored_facilities["address_stateOrRegion"].dropna().astype(str).unique()
        if s != "null"
    )
    return [{"label": s, "value": s} for s in states]


# Update facility table
@callback(
    Output("facility-table", "children"),
    [Input("apply-filters", "n_clicks"),
     Input("save-refresh-token", "data")],
    [State("grade-filter", "value"),
     State("state-filter", "value"),
     State("score-range", "value")]
)
def update_facility_table(n_clicks, save_refresh_token, grades, states, score_range):
    mask = pd.Series(True, index=scored_facilities.index)
    if grades:
        mask &= scored_facilities["quality_grade"].isin(grades)
    if states:
        mask &= scored_facilities["address_stateOrRegion"].isin(states)
    if score_range:
        mask &= scored_facilities["total_quality_score"].between(score_range[0], score_range[1])

    facilities = scored_facilities[mask].sort_values("total_quality_score").head(50).copy()
    facilities["score"] = facilities["total_quality_score"].round(1)
    facilities["top_gap"] = np.select(
        [
            facilities["specialties_score"] == 0,
            facilities["procedure_score"] == 0,
            facilities["equipment_score"] == 0,
            facilities["capacity_score"] == 0,
        ],
        [
            "Missing Specialties (20 pts)",
            "Missing Procedures (15 pts)",
            "Missing Equipment (13 pts)",
            "Missing Capacity (6 pts)",
        ],
        default="Incomplete data",
    )

    header = html.Thead(
        html.Tr([
            html.Th("Name"),
            html.Th("City"),
            html.Th("Facility Type"),
            html.Th("Score"),
            html.Th("Quality Grade"),
            html.Th("Top Gap"),
        ])
    )

    body = html.Tbody([
        html.Tr([
            html.Td(
                dbc.Button(
                    row["name"],
                    id={
                        "type": "facility-name-button",
                        "facility_id": row["unique_id"],
                        "facility_name": row["name"],
                    },
                    color="link",
                    className="p-0 text-start facility-link",
                )
            ),
            html.Td(row["address_city"]),
            html.Td(row["facilityTypeId"]),
            html.Td(row["score"]),
            html.Td(row["quality_grade"]),
            html.Td(row["top_gap"]),
        ])
        for _, row in facilities.iterrows()
    ])

    return dbc.Table(
        [header, body],
        striped=True,
        bordered=True,
        hover=True,
        responsive=True,
        class_name="modern-table align-middle",
    )


_INSIGHTS_PLACEHOLDER = html.Div()

# Open editor modal
@callback(
    [Output("editor-modal", "is_open"),
     Output("modal-title", "children"),
     Output("selected-facility-id", "data"),
     Output("save-refresh-token", "data"),
     Output("ai-recommendation-content", "children", allow_duplicate=True)],
    [Input({"type": "facility-name-button", "facility_id": ALL, "facility_name": ALL}, "n_clicks"),
     Input("cancel-edit", "n_clicks"),
     Input("save-edit", "n_clicks")],
    [State("editor-modal", "is_open"),
     State("modal-title", "children"),
     State("selected-facility-id", "data"),
     State("save-refresh-token", "data"),
     State({"type": "field-input", "field": ALL}, "id"),
     State({"type": "field-input", "field": ALL}, "value")],
    prevent_initial_call=True
)
def toggle_modal(name_clicks, cancel_clicks, save_clicks, is_open, modal_title, selected_facility_id, save_refresh_token, field_ids, field_values):
    triggered = ctx.triggered_id
    if triggered == "cancel-edit":
        return False, modal_title, None, no_update

    if triggered == "save-edit":
        if selected_facility_id:
            record = dict(get_facility_record(selected_facility_id) or {})
            if record:
                for field_id, value in zip(field_ids or [], field_values or []):
                    field_name = field_id.get("field")
                    if not field_name:
                        continue
                    record[field_name] = normalize_field_input(field_name, value, SPECIALTY_OPTIONS)

                updated = score_record(record)
                facility_idx = scored_facilities.index[scored_facilities["unique_id"] == selected_facility_id]
                if not facility_idx.empty:
                    for col, val in updated.items():
                        scored_facilities.loc[facility_idx, col] = val

        next_refresh = (save_refresh_token or 0) + 1
        return False, modal_title, None, next_refresh, no_update
    
    # Only open modal if triggered is a facility button AND it has actual clicks (count > 0)
    if isinstance(triggered, dict) and name_clicks and any(c is not None and c > 0 for c in name_clicks):
        facility_name = triggered.get("facility_name", "Facility")
        facility_id = triggered.get("facility_id")
        return True, f"Edit Facility: {facility_name}", facility_id, no_update, _INSIGHTS_PLACEHOLDER
    
    return no_update, no_update, no_update, no_update, no_update


@callback(
    Output("editor-content", "children"),
    [Input("selected-facility-id", "data"),
     Input({"type": "field-input", "field": ALL}, "value")],
    State("active-accordion-item", "data"),
    prevent_initial_call=True
)
def update_editor_content(facility_id, field_values, active_item):
    record = dict(get_facility_record(facility_id) or {})
    if not record:
        return html.Div()
    
    # If triggered by field changes, merge current values to show accurate badge counts
    if ctx.triggered_id != "selected-facility-id" and field_values:
        for input_info, value in zip(ctx.inputs_list[1], field_values):
            field_name = input_info["id"]["field"]
            record[field_name] = normalize_field_input(field_name, value, SPECIALTY_OPTIONS)

    return build_editor_content(record, SPECIALTY_OPTIONS, active_item or "tier1")


@callback(
    Output("active-accordion-item", "data"),
    Input("editor-accordion", "active_item")
)
def track_accordion_state(active_item):
    return active_item


# Live score recalculation as fields are edited or facility is selected
@callback(
    [Output("current-score", "children"),
     Output("current-grade", "children"),
     Output("score-progress", "value"),
     Output("score-progress", "label"),
     Output("score-breakdown", "children")],
    [Input("selected-facility-id", "data"),
     Input({"type": "field-input", "field": ALL}, "value")],
    prevent_initial_call=True
)
def recalculate_score(facility_id, field_values):
    record = dict(get_facility_record(facility_id) or {})
    if not record:
        return "", "", 0, "", html.Div()
    
    if ctx.triggered_id != "selected-facility-id" and field_values:
        for input_info, value in zip(ctx.inputs_list[1], field_values):
            field_name = input_info["id"]["field"]
            record[field_name] = normalize_field_input(field_name, value, SPECIALTY_OPTIONS)
    
    updated = score_record(record)
    total_score = float(updated.get("total_quality_score", 0.0))
    grade = format_facility_value(updated.get("quality_grade"))
    progress_value = max(0, min(100, round(total_score, 1)))
    return (
        f"{total_score:.1f}",
        grade,
        progress_value,
        f"{progress_value:.0f}/100",
        build_score_breakdown(updated),
    )


@callback(
    Output("ai-recommendation-content", "children"),
    Input("get-insights-btn", "n_clicks"),
    State("selected-facility-id", "data"),
    prevent_initial_call=True
)
def update_ai_recommendation(n_clicks, facility_id):
    if not n_clicks:
        return html.Div()
    if not facility_id:
        return html.Div()

    record = get_facility_record(facility_id)
    if not record:
        return dbc.Alert("Facility record not found.", color="warning", className="mb-0")

    try:
        payload = fetch_ai_recommendation(record)
        return build_recommendation_panel(payload)
    except Exception as exc:
        err = str(exc)
        short = err[:800] + "..." if len(err) > 800 else err
        return dbc.Alert(
            [html.Strong("Endpoint error: "), short],
            color="danger",
            className="mb-0",
        )


@callback(
    Output("genie-chat-overlay", "className"),
    [Input("genie-chat-open", "n_clicks"),
     Input("genie-chat-close", "n_clicks")],
    State("genie-chat-overlay", "className"),
    prevent_initial_call=True,
)
def toggle_genie_overlay(open_clicks, close_clicks, current_class):
    triggered = ctx.triggered_id
    if triggered == "genie-chat-open":
        return "genie-chat-overlay genie-visible"
    if triggered == "genie-chat-close":
        return "genie-chat-overlay genie-hidden"
    return current_class or "genie-chat-overlay genie-hidden"


@callback(
    Output("genie-chat-messages", "children"),
    Input("genie-chat-history", "data"),
)
def render_genie_chat(history):
    turns = history or []
    if not turns:
        return html.Div(
            "Hi, I am Genie. Ask me anything about healthcare data readiness.",
            className="genie-msg genie-msg-assistant",
        )

    return [
        html.Div(
            _clean_chat_markdown(str(turn.get("text", "")).strip()),
            className=(
                f"genie-msg genie-msg-{'user' if turn.get('role') == 'user' else 'assistant'}"
                + (" genie-msg-pending" if turn.get("pending") else "")
            ),
        )
        for turn in turns if str(turn.get("text", "")).strip()
    ]


@callback(
    [Output("genie-suggestion-0", "children"),
     Output("genie-suggestion-1", "children"),
     Output("genie-suggestion-2", "children"),
     Output("genie-suggestion-3", "children")],
    Input("genie-chat-history", "data"),
    prevent_initial_call=True,
)
def render_genie_suggestions(history):
    suggestions = _next_genie_questions(history)
    while len(suggestions) < 4:
        suggestions.append("")
    return suggestions[0], suggestions[1], suggestions[2], suggestions[3]


@callback(
    [Output("genie-chat-history", "data"),
     Output("genie-chat-input", "value"),
     Output("genie-chat-pending", "data"),
     Output("genie-stream-state", "data"),
    Output("genie-stream-interval", "disabled"),
    Output("genie-stream-interval", "n_intervals")],
    [Input("genie-chat-send", "n_clicks"),
     Input("genie-chat-input", "n_submit"),
     Input("genie-suggestion-0", "n_clicks"),
     Input("genie-suggestion-1", "n_clicks"),
     Input("genie-suggestion-2", "n_clicks"),
     Input("genie-suggestion-3", "n_clicks"),
     Input("genie-stream-interval", "n_intervals")],
    [State("genie-chat-input", "value"),
     State("genie-chat-history", "data"),
     State("genie-chat-pending", "data"),
     State("genie-stream-state", "data"),
     State("genie-suggestion-0", "children"),
     State("genie-suggestion-1", "children"),
     State("genie-suggestion-2", "children"),
     State("genie-suggestion-3", "children")],
    prevent_initial_call=True,
)
def handle_genie_chat(send_clicks, submit_count, s0_clicks, s1_clicks, s2_clicks, s3_clicks, n_intervals, question, history, pending_state, stream_state, s0_text, s1_text, s2_text, s3_text):
    triggered = ctx.triggered_id
    turns = list(history or [])
    pending = dict(pending_state or {"active": False, "question": ""})

    if triggered in {"genie-chat-send", "genie-chat-input", "genie-suggestion-0", "genie-suggestion-1", "genie-suggestion-2", "genie-suggestion-3"}:
        text = str(question or "").strip()
        suggestion_map = {
            "genie-suggestion-0": str(s0_text or "").strip(),
            "genie-suggestion-1": str(s1_text or "").strip(),
            "genie-suggestion-2": str(s2_text or "").strip(),
            "genie-suggestion-3": str(s3_text or "").strip(),
        }
        if triggered in suggestion_map:
            text = suggestion_map[triggered]
        if not text:
            return no_update, no_update, no_update, no_update, no_update, no_update

        if pending.get("active"):
            return no_update, no_update, no_update, no_update, no_update, no_update

        # Step 1: immediately show user message + thinking indicator, enable interval
        turns.append({"role": "user", "text": text})
        turns.append({"role": "assistant", "text": "Thinking...", "pending": True})
        turns = turns[-20:]
        new_pending = {"active": True, "question": text}
        new_state = {"active": True, "full_text": "", "index": 0}
        return turns, "", new_pending, new_state, False, 0  # interval enabled, reset counter

    if triggered == "genie-stream-interval":
        if not pending.get("active"):
            return no_update, no_update, no_update, no_update, True, no_update  # disable interval

        # Step 2: make the actual API call
        question_text = pending.get("question", "")
        # Remove the "Thinking..." placeholder
        turns = [t for t in turns if not t.get("pending")]
        try:
            answer = fetch_genie_chat_answer(question_text, turns)
            if not str(answer).lower().startswith("unable to reach ai endpoints"):
                answer = _format_genie_answer(answer)
        except Exception as exc:
            answer = f"Unable to answer right now: {str(exc)[:220]}"

        turns.append({"role": "assistant", "text": answer})
        turns = turns[-20:]
        new_pending = {"active": False, "question": ""}
        new_state = {"active": False, "full_text": "", "index": 0}
        return turns, no_update, new_pending, new_state, True, no_update  # disable interval

    return no_update, no_update, no_update, no_update, no_update, no_update


# Run the Dash app
if __name__ == '__main__':
    port = int(os.environ.get("DATABRICKS_APP_PORT", 8200))
    app.run(debug=False, host='0.0.0.0', port=port, threaded=True)
