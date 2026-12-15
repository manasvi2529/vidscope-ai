"""Streamlit Knowledge Map builder, explorer, SVG visualizer, and provenance inspector."""

from __future__ import annotations

import html
import math

import streamlit as st

from vidscope.answering.llm_client import GeminiStructuredClient
from vidscope.core.config import Settings
from vidscope.core.exceptions import VidScopeError, sanitize_error_message
from vidscope.db.repository import VideoRepository
from vidscope.knowledge.extractor import KnowledgeExtractionService
from vidscope.knowledge.graph_builder import KnowledgeGraphBuilder
from vidscope.knowledge.models import (
    GraphExplorationResult,
    KnowledgeEvidenceRecord,
    NodeType,
    ProvenanceType,
)
from vidscope.knowledge.queries import KnowledgeGraphQueryService
from vidscope.knowledge.repository import KnowledgeGraphRepository
from vidscope.ui.theme import esc, status_pill_html

_SVG_MAX_NODES = 20

_NODE_TYPE_COLORS: dict[NodeType, tuple[str, str]] = {
    NodeType.CONCEPT: ("#172554", "#60a5fa"),
    NodeType.METHOD: ("#1e1b4b", "#a78bfa"),
    NodeType.PROCESS: ("#0f293a", "#38bdf8"),
    NodeType.ENTITY: ("#064e3b", "#34d399"),
    NodeType.TECHNICAL_TERM: ("#1e293b", "#94a3b8"),
    NodeType.CLAIM: ("#3b1c32", "#f472b6"),
}


def _build_kg_builder(
    *,
    kg_repository: KnowledgeGraphRepository,
    settings: Settings,
) -> KnowledgeGraphBuilder:
    llm_client = GeminiStructuredClient(settings=settings)
    extractor = KnowledgeExtractionService(llm_client=llm_client, settings=settings)
    return KnowledgeGraphBuilder(
        repository=kg_repository,
        extractor=extractor,
        settings=settings,
    )


def _safe_error(exc: Exception, settings: Settings) -> None:
    secret = None
    try:
        secret = settings.google_api_key.get_secret_value() if settings.google_api_key else None
    except Exception:
        secret = None
    msg = sanitize_error_message(str(exc), secret)
    if isinstance(exc, VidScopeError) and exc.hint:
        st.error(f"{msg} Hint: {sanitize_error_message(exc.hint, secret)}")
    else:
        st.error(f"Knowledge Map operation failed safely: {msg}")


def _format_evidence_link(ev: KnowledgeEvidenceRecord) -> str:
    label = f"{ev.video_title} \u2014 {ev.timestamp_label}"
    if ev.timestamp_url:
        return f"[{label}]({ev.timestamp_url})"
    return label


def _render_evidence_records(records: list[KnowledgeEvidenceRecord], *, prefix_key: str) -> None:
    if not records:
        st.caption("No transcript evidence rows attached.")
        return
    for idx, ev in enumerate(records, start=1):
        prov = (
            "Explicit Statement"
            if ev.evidence_type == ProvenanceType.EXPLICIT
            else (
                "Paraphrased"
                if ev.evidence_type == ProvenanceType.PARAPHRASED
                else "Model-Inferred"
            )
        )
        link = _format_evidence_link(ev)
        st.markdown(f"- **{prov}** | {link} | Segment `{ev.segment_id}`")
        with st.expander(f"Excerpt #{idx} ({ev.timestamp_label})", expanded=False):
            st.write(ev.excerpt)


def _render_svg_subgraph(exploration: GraphExplorationResult) -> None:
    """Render a styled SVG Knowledge Map from persisted Neon DB nodes and edges."""
    nodes = exploration.nodes[:_SVG_MAX_NODES]
    node_ids = {n.id for n in nodes}
    edges = [
        e
        for e in exploration.edges
        if e.source_node_id in node_ids and e.target_node_id in node_ids
    ]
    if not nodes:
        return

    st.markdown(
        f"""
        <div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.5rem;">
            {status_pill_html("Center Node (Active Focus)", "blue")}
            {status_pill_html("Solid Cyan: Direct / Paraphrased Edge", "blue")}
            {status_pill_html("Dashed Amber: Model-Inferred Edge", "amber")}
            {status_pill_html("Violet Border: Method / Process", "violet")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    width, height = 780, 430
    cx, cy = width / 2.0, height / 2.0
    coords: dict[str, tuple[float, float]] = {exploration.center_node.id: (cx, cy)}
    others = [n for n in nodes if n.id != exploration.center_node.id]
    radius_x = 278.0
    radius_y = 158.0
    for idx, node in enumerate(others):
        angle = (2.0 * math.pi * idx) / max(1, len(others))
        coords[node.id] = (
            cx + radius_x * math.cos(angle),
            cy + radius_y * math.sin(angle),
        )

    svg_parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="380" '
        'xmlns="http://www.w3.org/2000/svg" '
        'style="background:#070c18;border-radius:14px;border:1px solid rgba(148,163,184,0.22);">'
    ]
    for edge in edges:
        x1, y1 = coords[edge.source_node_id]
        x2, y2 = coords[edge.target_node_id]
        stroke = "#f59e0b" if edge.is_inferred else "#38bdf8"
        dash = ' stroke-dasharray="5,4"' if edge.is_inferred else ""
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        rel_label = html.escape(edge.relationship_type[:22])
        svg_parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="1.8" opacity="0.88"{dash}/>'
        )
        svg_parts.append(
            f'<text x="{mx:.1f}" y="{my - 5:.1f}" fill="#cbd5e1" font-size="10" '
            f'font-family="JetBrains Mono, monospace" text-anchor="middle">{rel_label}</text>'
        )

    for node in nodes:
        nx, ny = coords[node.id]
        is_center = node.id == exploration.center_node.id
        fill_default, stroke_default = _NODE_TYPE_COLORS.get(
            node.node_type, ("#121c32", "#64748b")
        )
        fill = "#2563eb" if is_center else fill_default
        stroke = "#93c5fd" if is_center else stroke_default
        label = html.escape(
            node.canonical_name[:22] + ("..." if len(node.canonical_name) > 22 else "")
        )
        svg_parts.append(
            f'<rect x="{nx - 74:.1f}" y="{ny - 18:.1f}" width="148" height="36" rx="9" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{"2" if is_center else "1.4"}"/>'
        )
        svg_parts.append(
            f'<text x="{nx:.1f}" y="{ny + 4:.1f}" fill="#f8fafc" font-size="11" '
            f'font-family="Plus Jakarta Sans, sans-serif" '
            f'font-weight="{"700" if is_center else "500"}" text-anchor="middle">{label}</text>'
        )

    svg_parts.append("</svg>")
    st.markdown("".join(svg_parts), unsafe_allow_html=True)
    st.caption(
        "Subgraph preview capped at 20 connected entities from persisted Neon PostgreSQL knowledge tables."
    )


def render_knowledge_graph_tab(
    *,
    repository: VideoRepository,
    session_factory,
    settings: Settings,
    active_workspace_id: str | None = None,
) -> None:
    """Render Knowledge Map construction, entity search, interactive SVG map, and transcript provenance."""
    st.markdown("## Knowledge Map")
    st.caption(
        "Explore canonicalized concepts, methods, claims, and cross-video relationships backed by verified Neon transcript provenance."
    )

    try:
        workspaces = repository.list_workspaces()
    except VidScopeError as exc:
        _safe_error(exc, settings)
        return

    if not workspaces:
        st.info("No workspaces found. Ingest a YouTube video first.")
        return

    ws_labels = {
        ws.id: f"{ws.name} (Default)" if ws.is_default else ws.name
        for ws in workspaces
    }
    ws_ids = [ws.id for ws in workspaces]
    default_idx = ws_ids.index(active_workspace_id) if active_workspace_id in ws_ids else 0
    selected_ws_id = st.selectbox(
        "Knowledge Map Workspace",
        options=ws_ids,
        index=default_idx,
        format_func=lambda wid: ws_labels.get(wid, wid),
        key="kg_workspace_select",
    )

    videos = repository.list_videos(workspace_id=selected_ws_id, limit=200)
    if not videos:
        st.info("No ingested videos in this workspace yet. Ingest videos first to extract knowledge.")
        return

    video_labels = {
        v.id: f"{v.title} ({v.youtube_id or v.id[:8]})" for v in videos
    }
    kg_repo = KnowledgeGraphRepository(session_factory)
    query_service = KnowledgeGraphQueryService(kg_repo, settings=settings)

    stats = kg_repo.get_checkpoint_stats(selected_ws_id)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Segments", str(stats["total_segments"]))
    s2.metric("Extracted", str(stats["completed_segments"]))
    s3.metric("Pending", str(stats["pending_segments"]))
    s4.metric("Failed", str(stats["failed_segments"]))

    with st.expander("Advanced Settings: Build / Update Workspace Knowledge Map", expanded=False):
        build_video_ids = st.multiselect(
            "Videos to process (leave empty to process uncached segments across all workspace videos)",
            options=[v.id for v in videos],
            format_func=lambda vid: video_labels.get(vid, vid),
            key="kg_video_multiselect",
        )
        max_segs = st.slider(
            "Max segments per extraction run (cost control)",
            min_value=1,
            max_value=max(24, settings.kg_max_segments_per_run),
            value=min(settings.kg_extraction_batch_segments, settings.kg_max_segments_per_run),
            key="kg_max_segments_slider",
        )
        if st.button("Build / Update Knowledge Graph", type="primary", key="kg_build_button"):
            with st.spinner("Extracting provenance-verified knowledge and resolving entities..."):
                try:
                    builder = _build_kg_builder(kg_repository=kg_repo, settings=settings)
                    summary = builder.build(
                        workspace_id=selected_ws_id,
                        video_ids=build_video_ids or None,
                        max_segments=max_segs,
                    )
                    st.session_state["kg_last_build_summary"] = summary
                except Exception as exc:
                    _safe_error(exc, settings)

        last_summary = st.session_state.get("kg_last_build_summary")
        if last_summary is not None:
            if last_summary.error_category:
                st.error(f"[{last_summary.error_category}] {last_summary.error_message}")
            st.success(
                f"Processed {last_summary.processed_segments} segment(s) "
                f"(skipped {last_summary.skipped_cached_segments} cached, failed {last_summary.failed_segments}). "
                f"Nodes touched: {last_summary.nodes_created_or_updated}, "
                f"Edges touched: {last_summary.edges_created_or_updated}, "
                f"Evidence links added: {last_summary.evidence_attached}."
            )

    st.divider()
    st.markdown("### Explore Stored Knowledge Map")
    col_q, col_type, col_scope = st.columns([2, 1, 1])
    with col_q:
        search_q = st.text_input(
            "Search concept or entity name",
            placeholder="e.g., gradient descent, weights, neuron",
            key="kg_search_input",
        )
    with col_type:
        type_options: list[NodeType | None] = [None] + list(NodeType)
        selected_type = st.selectbox(
            "Node type",
            options=type_options,
            format_func=lambda t: "All types" if t is None else t.value.replace("_", " ").title(),
            key="kg_type_filter",
        )
    with col_scope:
        scope_mode = st.selectbox(
            "Video scope",
            options=["All Workspace Concepts", "Shared Across Videos", "Unique to Selected Video"],
            key="kg_scope_mode",
        )

    filter_video_id: str | None = None
    if scope_mode == "Unique to Selected Video":
        filter_video_id = st.selectbox(
            "Target video for unique concepts",
            options=[v.id for v in videos],
            format_func=lambda vid: video_labels.get(vid, vid),
            key="kg_unique_video_select",
        )

    if scope_mode == "Shared Across Videos":
        nodes = query_service.find_shared_concepts(workspace_id=selected_ws_id)
        if search_q.strip():
            ql = search_q.strip().lower()
            nodes = [n for n in nodes if ql in n.canonical_name.lower() or ql in (n.description or "").lower()]
        if selected_type is not None:
            nodes = [n for n in nodes if n.node_type == selected_type]
    elif scope_mode == "Unique to Selected Video" and filter_video_id:
        nodes = query_service.find_unique_concepts(workspace_id=selected_ws_id, video_id=filter_video_id)
        if search_q.strip():
            ql = search_q.strip().lower()
            nodes = [n for n in nodes if ql in n.canonical_name.lower() or ql in (n.description or "").lower()]
        if selected_type is not None:
            nodes = [n for n in nodes if n.node_type == selected_type]
    else:
        nodes = query_service.search_concepts(
            workspace_id=selected_ws_id,
            query=search_q,
            node_type=selected_type,
            limit=100,
        )

    if not nodes:
        st.info("No matching knowledge nodes stored yet for this workspace/filter.")
        return

    c_node, c_hop = st.columns([3, 1])
    with c_node:
        node_options = {
            n.id: f"{n.canonical_name} [{n.node_type.value}] ({len(n.supporting_video_ids)} video(s), {n.evidence_count} excerpt(s))"
            for n in nodes
        }
        selected_node_id = st.selectbox(
            "Select concept/entity to inspect",
            options=[n.id for n in nodes],
            format_func=lambda nid: node_options.get(nid, nid),
            key="kg_node_select",
        )
    with c_hop:
        depth = st.slider(
            "Traversal depth (hops)",
            min_value=1,
            max_value=query_service.max_traversal_depth,
            value=min(2, query_service.max_traversal_depth),
            key="kg_depth_slider",
        )

    exploration = query_service.explore_concept(
        workspace_id=selected_ws_id,
        concept_or_node_id=selected_node_id,
        depth=depth,
    )
    center = exploration.center_node

    st.markdown(
        f"""
        <div class="vs-card-elevated" style="margin:0.75rem 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <h3 style="margin:0;font-size:1.3rem;">{esc(center.canonical_name)}</h3>
                {status_pill_html(center.node_type.value.upper(), "violet")}
            </div>
            <p style="margin:0.5rem 0 0.45rem 0;color:#cbd5e1;">{esc(center.description or "Canonical concept node.")}</p>
            <div style="font-size:0.82rem;color:#94a3b8;">
                <strong>Aliases:</strong> {esc(", ".join(center.surface_forms) or center.canonical_name)} ·
                <strong>Sources:</strong> {esc(", ".join(center.supporting_video_titles) or "None")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(exploration.nodes) > 1 or exploration.edges:
        _render_svg_subgraph(exploration)

    st.markdown("**Supporting Transcript Provenance**")
    _render_evidence_records(center.evidence, prefix_key=f"node_{center.id}")

    st.markdown("**Related Concepts & Relationships**")
    if not exploration.edges:
        st.caption("No edges stored within the selected traversal depth yet.")
    else:
        edge_rows = [
            {
                "Source": e.source_name,
                "Relationship": e.relationship_type,
                "Target": e.target_name,
                "Provenance": (
                    "MODEL-INFERRED" if e.is_inferred else e.extraction_method.value.upper()
                ),
                "Confidence": e.confidence_label.value,
                "Description": e.relationship_description,
                "Evidence Segments": e.evidence_count,
            }
            for e in exploration.edges
        ]
        st.dataframe(edge_rows, width="stretch", hide_index=True)

        edge_select_map = {
            e.id: f"{e.source_name} --[{e.relationship_type}]--> {e.target_name} ({e.extraction_method.value})"
            for e in exploration.edges
        }
        chosen_edge_id = st.selectbox(
            "Inspect transcript evidence behind relationship",
            options=[e.id for e in exploration.edges],
            format_func=lambda eid: edge_select_map.get(eid, eid),
            key="kg_edge_evidence_select",
        )
        edge_dto, edge_evs = query_service.get_relationship_evidence(
            workspace_id=selected_ws_id,
            edge_id=chosen_edge_id,
        )
        st.markdown(
            f"**{edge_dto.source_name}** -> `{edge_dto.relationship_type}` -> **{edge_dto.target_name}** "
            f"(`{edge_dto.extraction_method.value}` / confidence `{edge_dto.confidence_label.value}`): "
            f"{edge_dto.relationship_description}"
        )
        _render_evidence_records(edge_evs, prefix_key=f"edge_{edge_dto.id}")
