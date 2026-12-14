"""3-tab Streamlit UI for Copilot Chat, CDC Pipeline Inspector, and Evaluation Dashboard."""

from __future__ import annotations

import os
from typing import Any

import httpx

ROLES: tuple[str, ...] = ("analyst", "data_engineer", "admin")
DOMAINS: tuple[str, ...] = ("all", "catalog", "runbook", "incident", "policy")
SEARCH_MODES: tuple[str, ...] = ("hybrid_rerank", "vector_only")
EVAL_METRICS: tuple[str, ...] = (
    "recall_at_5",
    "mrr_at_5",
    "rbac_isolation_rate",
    "faithfulness",
    "answer_relevance",
)


def get_api_url() -> str:
    """Return configured FastAPI base URL without trailing slash."""
    return os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def build_query_payload(
    question: str,
    user_role: str,
    domain: str,
    search_mode: str,
    chat_history: list[dict[str, str]],
) -> dict[str, Any]:
    """Build the JSON payload for ``POST /api/v1/query``."""
    return {
        "question": question,
        "user_role": user_role,
        "domain": None if domain == "all" else domain,
        "search_mode": search_mode,
        "chat_history": list(chat_history),
    }


def summarize_sync_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count ``synced``, ``deleted``, ``failed``, and total docs from sync state rows."""
    counts = {"total": len(records), "synced": 0, "deleted": 0, "failed": 0}
    for row in records:
        status = str(row.get("status", ""))
        if status in counts:
            counts[status] += 1
    return counts


def prepare_eval_chart_data(eval_runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Align latest ``vector_only`` and ``hybrid_rerank`` scores across evaluation metrics."""
    if not eval_runs:
        return []

    ordered_runs = sorted(
        eval_runs,
        key=lambda row: str(row.get("created_at") or ""),
        reverse=True,
    )
    latest_by_mode: dict[str, dict[str, Any]] = {}
    for run in ordered_runs:
        mode = str(run.get("search_mode", ""))
        if mode in SEARCH_MODES and mode not in latest_by_mode:
            latest_by_mode[mode] = run

    if not latest_by_mode:
        return []

    return [
        {
            "metric": metric,
            "vector_only": float(latest_by_mode.get("vector_only", {}).get(metric, 0.0)),
            "hybrid_rerank": float(latest_by_mode.get("hybrid_rerank", {}).get(metric, 0.0)),
        }
        for metric in EVAL_METRICS
    ]


def format_latency_metrics(latency: dict[str, Any]) -> dict[str, int]:
    """Extract integer millisecond latency fields with safe zero defaults."""
    return {
        "retrieval_ms": int(latency.get("retrieval_ms", 0) or 0),
        "rerank_ms": int(latency.get("rerank_ms", 0) or 0),
        "llm_ms": int(latency.get("llm_ms", 0) or 0),
        "total_ms": int(latency.get("total_ms", 0) or 0),
    }


def _request_json(
    method: str,
    api_url: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    timeout: float = 60.0,
    client: httpx.Client | None = None,
) -> Any:
    base = api_url.rstrip("/")
    if client is not None:
        target = path if str(client.base_url) else f"{base}{path}"
        response = client.request(
            method,
            target,
            json=json_body,
            params=params,
            timeout=timeout,
        )
        response.raise_for_status()
        return response.json()

    with httpx.Client(base_url=base, timeout=timeout) as managed_client:
        response = managed_client.request(
            method,
            path,
            json=json_body,
            params=params,
        )
        response.raise_for_status()
        return response.json()


def fetch_health(api_url: str, client: httpx.Client | None = None) -> dict[str, Any]:
    """Fetch FastAPI and backing service health status."""
    return _request_json("GET", api_url, "/health", timeout=10.0, client=client)


def post_query(
    api_url: str,
    payload: dict[str, Any],
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Send a query to ``POST /api/v1/query``."""
    return _request_json(
        "POST",
        api_url,
        "/api/v1/query",
        json_body=payload,
        timeout=90.0,
        client=client,
    )


def post_feedback(
    api_url: str,
    trace_id: str,
    feedback: int,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Submit thumbs-up (1) or thumbs-down (-1) feedback for a trace."""
    return _request_json(
        "POST",
        api_url,
        "/api/v1/feedback",
        json_body={"trace_id": trace_id, "feedback": feedback},
        timeout=15.0,
        client=client,
    )


def fetch_sync_state(api_url: str, client: httpx.Client | None = None) -> list[dict[str, Any]]:
    """Fetch ``doc_sync_state`` rows from ``GET /api/v1/sync/state``."""
    return _request_json("GET", api_url, "/api/v1/sync/state", timeout=15.0, client=client)


def trigger_sync(api_url: str, client: httpx.Client | None = None) -> dict[str, Any]:
    """Trigger incremental CDC ingestion via ``POST /api/v1/sync/trigger``."""
    return _request_json("POST", api_url, "/api/v1/sync/trigger", timeout=300.0, client=client)


def simulate_cdc(api_url: str, client: httpx.Client | None = None) -> dict[str, Any]:
    """Apply v2 CDC demo changes and run incremental ingestion."""
    return _request_json(
        "POST",
        api_url,
        "/api/v1/sync/simulate-cdc",
        timeout=300.0,
        client=client,
    )


def fetch_latest_eval(api_url: str, client: httpx.Client | None = None) -> list[dict[str, Any]]:
    """Fetch recent evaluation benchmark runs."""
    return _request_json("GET", api_url, "/api/v1/eval/latest", timeout=15.0, client=client)


def run_eval_benchmark(api_url: str, client: httpx.Client | None = None) -> dict[str, Any]:
    """Trigger automated evaluation across ``vector_only`` and ``hybrid_rerank``."""
    return _request_json("POST", api_url, "/api/v1/eval/run", timeout=600.0, client=client)


def fetch_query_logs(
    api_url: str,
    limit: int = 20,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Fetch recent query telemetry logs from ``GET /api/v1/query/logs``."""
    return _request_json(
        "GET",
        api_url,
        "/api/v1/query/logs",
        params={"limit": limit},
        timeout=15.0,
        client=client,
    )


def _render_sidebar(st: Any, api_url: str) -> tuple[str, str, str]:
    st.sidebar.title("Copilot Controls")

    try:
        health = fetch_health(api_url)
        status = health.get("status", "unknown")
        services = health.get("services", {})
        if status == "ok":
            st.sidebar.success("API Health: ok")
        else:
            st.sidebar.warning(f"API Health: {status}")
        for svc, svc_status in services.items():
            st.sidebar.caption(f"{svc}: {svc_status}")
    except Exception as exc:
        st.sidebar.error(f"API Health: unreachable ({exc})")

    st.sidebar.divider()
    user_role = st.sidebar.selectbox("Role (RBAC)", list(ROLES), index=0)
    domain = st.sidebar.selectbox("Domain Filter", list(DOMAINS), index=0)
    search_mode = st.sidebar.radio("Search Mode", list(SEARCH_MODES), index=0)
    return str(user_role), str(domain), str(search_mode)


def _render_chat_tab(
    st: Any,
    api_url: str,
    user_role: str,
    domain: str,
    search_mode: str,
) -> None:
    st.subheader("Enterprise Data Catalog & Incident Copilot")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            if msg.get("fallback_used"):
                st.warning(
                    "Gemini rate-limit fallback active: displaying top retrieved chunks directly."
                )
            st.markdown(msg["content"])
            if msg.get("rewritten_question"):
                st.caption(f"Rewritten query: `{msg['rewritten_question']}`")
            if msg.get("citations"):
                st.caption("Citations: " + ", ".join(f"`{c}`" for c in msg["citations"]))

            if msg["role"] == "assistant":
                latency = format_latency_metrics(msg.get("latency", {}))
                chunks = msg.get("chunks", [])
                with st.expander("Retrieved Chunks & Latency Breakdown"):
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Retrieval (ms)", latency["retrieval_ms"])
                    c2.metric("Rerank (ms)", latency["rerank_ms"])
                    c3.metric("LLM (ms)", latency["llm_ms"])
                    c4.metric("Total (ms)", latency["total_ms"])
                    if not chunks:
                        st.info("No authorized chunks exceeded the relevance threshold.")
                    for idx, chunk in enumerate(chunks, start=1):
                        st.markdown(
                            f"**{idx}. `{chunk.get('doc_id', '')}`** "
                            f"(score: `{chunk.get('score', 0.0):.4f}`, "
                            f"domain: `{chunk.get('domain', '')}`, "
                            f"roles: `{chunk.get('allowed_roles', [])}`)"
                        )
                        st.text(chunk.get("content", ""))

                trace_id = msg.get("trace_id")
                if trace_id:
                    col_up, col_down, col_status = st.columns([1, 1, 6])
                    if col_up.button("👍", key=f"thumb_up_{trace_id}"):
                        try:
                            post_feedback(api_url, trace_id, 1)
                            msg["feedback"] = 1
                        except Exception as exc:
                            st.error(f"Feedback failed: {exc}")
                    if col_down.button("👎", key=f"thumb_down_{trace_id}"):
                        try:
                            post_feedback(api_url, trace_id, -1)
                            msg["feedback"] = -1
                        except Exception as exc:
                            st.error(f"Feedback failed: {exc}")
                    if msg.get("feedback") is not None:
                        label = "Helpful (👍)" if msg["feedback"] == 1 else "Not helpful (👎)"
                        col_status.caption(f"Recorded: {label}")

    prompt = st.chat_input("Ask about dbt models, error codes, incidents, or policies...")
    if prompt:
        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_history
        ]
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        payload = build_query_payload(
            question=prompt,
            user_role=user_role,
            domain=domain,
            search_mode=search_mode,
            chat_history=prior_history,
        )
        try:
            with st.spinner("Retrieving evidence and generating grounded answer..."):
                result = post_query(api_url, payload)
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": result.get("answer", ""),
                    "citations": result.get("citations", []),
                    "chunks": result.get("chunks", []),
                    "latency": result.get("latency", {}),
                    "fallback_used": bool(result.get("fallback_used", False)),
                    "rewritten_question": result.get("rewritten_question"),
                    "trace_id": result.get("trace_id"),
                    "feedback": None,
                }
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Query request failed: {exc}")


def _render_cdc_tab(st: Any, api_url: str, pd: Any) -> None:
    st.subheader("Data Pipeline & CDC Inspector")

    col_sync, col_cdc = st.columns(2)
    if col_sync.button("Trigger Incremental Sync", width="stretch"):
        try:
            with st.spinner("Running incremental CDC sync..."):
                summary = trigger_sync(api_url)
            st.success(
                f"Sync complete — upserted: {summary.get('upserted', 0)}, "
                f"deleted: {summary.get('deleted', 0)}, "
                f"unchanged: {summary.get('unchanged', 0)}, "
                f"failed: {summary.get('failed', 0)}"
            )
        except Exception as exc:
            st.error(f"Incremental sync failed: {exc}")

    if col_cdc.button("Simulate v2 Update & Delete", width="stretch"):
        try:
            with st.spinner("Applying v2 changes and running CDC flow..."):
                cdc_result = simulate_cdc(api_url)
            st.success(
                f"CDC simulation complete — upserted: {cdc_result.get('upserted', 0)}, "
                f"deleted: {cdc_result.get('deleted', 0)}, "
                f"unchanged: {cdc_result.get('unchanged', 0)}"
            )
            if "changes" in cdc_result:
                st.json(cdc_result["changes"])
        except Exception as exc:
            st.error(f"CDC simulation failed: {exc}")

    try:
        records = fetch_sync_state(api_url)
    except Exception as exc:
        st.error(f"Could not fetch sync state: {exc}")
        return

    counts = summarize_sync_counts(records)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Tracked", counts["total"])
    m2.metric("Synced", counts["synced"])
    m3.metric("Deleted (Tombstoned)", counts["deleted"])
    m4.metric("Failed", counts["failed"])

    if records:
        st.dataframe(pd.DataFrame(records), width="stretch")
    else:
        st.info("No documents recorded in doc_sync_state yet. Trigger an incremental sync.")


def _render_eval_tab(st: Any, api_url: str, pd: Any) -> None:
    st.subheader("Evaluation & Telemetry Dashboard")

    if st.button("Run Evaluation Benchmark"):
        try:
            with st.spinner("Running 30-question benchmark (vector_only vs hybrid_rerank)..."):
                run_eval_benchmark(api_url)
            st.success("Evaluation benchmark completed and saved.")
        except Exception as exc:
            st.error(f"Evaluation run failed: {exc}")

    try:
        eval_runs = fetch_latest_eval(api_url)
    except Exception as exc:
        st.error(f"Could not load evaluation runs: {exc}")
        eval_runs = []

    chart_rows = prepare_eval_chart_data(eval_runs)
    if chart_rows:
        st.markdown("#### Retrieval & Groundedness Comparison (`vector_only` vs `hybrid_rerank`)")
        chart_df = pd.DataFrame(chart_rows).set_index("metric")
        st.bar_chart(chart_df, stack=False)
        st.dataframe(pd.DataFrame(eval_runs), width="stretch")
    else:
        st.info("No evaluation runs recorded yet. Click 'Run Evaluation Benchmark' to evaluate.")

    st.divider()
    st.markdown("#### Recent Query Telemetry (`query_logs`)")
    try:
        logs = fetch_query_logs(api_url, limit=20)
        if logs:
            st.dataframe(pd.DataFrame(logs), width="stretch")
        else:
            st.info("No query logs recorded yet.")
    except Exception as exc:
        st.error(f"Could not load query logs: {exc}")


def main() -> None:
    """Launch the 3-tab Streamlit UI."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(
        page_title="Enterprise Data Catalog & Incident Copilot",
        layout="wide",
    )
    api_url = get_api_url()
    user_role, domain, search_mode = _render_sidebar(st, api_url)

    tab_chat, tab_cdc, tab_eval = st.tabs(
        [
            "Copilot Chat",
            "Data Pipeline & CDC Inspector",
            "Evaluation & Telemetry Dashboard",
        ]
    )
    with tab_chat:
        _render_chat_tab(st, api_url, user_role, domain, search_mode)
    with tab_cdc:
        _render_cdc_tab(st, api_url, pd)
    with tab_eval:
        _render_eval_tab(st, api_url, pd)


if __name__ == "__main__":
    main()
