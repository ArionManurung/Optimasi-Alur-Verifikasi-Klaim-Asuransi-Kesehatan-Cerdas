"""
Aplikasi Web Interaktif Berbasis Gradio (Milestone 5) — Allianz Claim AI Copilot.
Mengemas seluruh pipeline sistem agen cerdas (Milestone 1 s.d. Milestone 4) ke dalam
antarmuka gr.Blocks & gr.Chatbot dengan streaming token, grounded sources interaktif,
accordion jejak penalaran (<details> & gr.Accordion), indikator status alat MCP,
manajemen sesi multi-turn, serta kontrol Human-in-the-Loop.
"""

from __future__ import annotations

import asyncio
import html
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Optional

# Nonaktifkan telemetri jaringan Gradio agar stabil di lingkungan offline/terbatas
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd
import plotly.express as px

from agent_core import (
    COLLECTION_NAME,
    OOD_THRESHOLD,
    PRIMARY_MODEL,
    cari_sop_terstruktur,
    probe_system_health,
    stream_react_agent,
)
from mcp_server import (
    DB_PATH,
    GRAPH_ALLIANZ,
    INITIAL_KLAIM_SEED,
    _get_db_connection,
    hitung_rute_ucs,
)
from src.tugas02_milestone2 import (
    CSPSolver,
    GASolver,
    generate_allianz_problem_large,
    generate_allianz_problem_small,
)

PROJECT_ROOT = Path(__file__).resolve().parent
GRAPH_IMAGE_PATH = PROJECT_ROOT / "graph_alianz.png"
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"

ALL_MCP_TOOLS = [
    ("cek_status_klaim", "SQLite Operasional (M4)"),
    ("hitung_estimasi_manfaat", "Kalkulator Manfaat Polis (M4)"),
    ("hitung_rute_ucs", "Uniform Cost Search (M1)"),
    ("alokasi_jadwal_verifikator", "CSP AC-3+MRV / GA (M2)"),
]

QUICK_SCENARIOS = {
    "s1": (
        "Tolong cek status klaim CL-2026-0487, lalu hitung estimasi pencairannya "
        "jika persentase tanggungannya 80%. Jelaskan juga rute verifikasi tercepatnya menurut SOP."
    ),
    "s2": (
        "Jika persentase tanggungan untuk klaim tersebut dinaikkan menjadi 90%, "
        "berapa estimasi pencairannya sekarang dan berapa selisihnya?"
    ),
    "s3": "Cek status klaim nomor 0487 dong.",
    "s4": (
        "Tolong cek status klaim CL-2026-0485 dan jelaskan prosedur audit investigasi fraud "
        "serta jadwal evaluator CSP yang relevan."
    ),
    "s5": "Bagaimana cara mengurus perpanjangan STNK kendaraan yang hilang dan berapa biaya pajaknya?",
}

WELCOME_MESSAGE = (
    "Halo! Saya **Allianz Claim AI Copilot** 🛡️.\n\n"
    "Saya mengintegrasikan **Milestone 1 (UCS Routing)**, **Milestone 2 (CSP Penjadwalan)**, "
    "**Milestone 3 (RAG 205 Chunk SOP)**, dan **Milestone 4 (ReAct Agent + FastMCP SQLite)**.\n\n"
    "Anda dapat mencoba pertanyaan multi-turn, misalnya:\n"
    "- *Cek status klaim `CL-2026-0487` dan hitung estimasi pencairan 80%*\n"
    "- *Lalu lanjutkan:* *\"Bagaimana jika tanggungannya 90%?\"* *(konteks multi-turn tetap terjaga)*\n"
    "- *Uji penolakan aman (OOD) atau self-correction nomor klaim `0487`*"
)

APP_CSS = """
.allianz-hero {
    background: linear-gradient(135deg, #002966 0%, #003781 55%, #0066b2 100%);
    color: #ffffff;
    padding: 20px 26px;
    border-radius: 14px;
    box-shadow: 0 8px 24px rgba(0, 55, 129, 0.18);
    margin-bottom: 12px;
}
.allianz-hero h1 {
    margin: 0;
    font-size: 1.55rem;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.01em;
}
.allianz-hero p {
    margin: 6px 0 0 0;
    color: #dbeafe !important;
    font-size: 0.92rem;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #ffffff;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
}
.status-bar-card {
    background: #ffffff;
    border: 1px solid #dbe4f0;
    border-left: 5px solid #003781;
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.88rem;
    color: #1e293b;
}
.panel-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.mcp-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-top: 8px;
}
.mcp-item {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8px 10px;
    background: #f8fafc;
    font-size: 0.80rem;
}
.mcp-item.active {
    border-color: #3b82f6;
    background: #eff6ff;
}
.mcp-item.ok {
    border-color: #10b981;
    background: #ecfdf5;
}
.mcp-item.err {
    border-color: #f59e0b;
    background: #fffbeb;
}
.pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
}
.pill-ok { background: #d1fae5; color: #065f46; }
.pill-run { background: #dbeafe; color: #1e40af; }
.pill-warn { background: #fef3c7; color: #92400e; }
.pill-err { background: #fee2e2; color: #991b1b; }
.pill-idle { background: #e2e8f0; color: #334155; }
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 12px;
}
.kpi-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-top: 4px solid #003781;
    border-radius: 10px;
    padding: 12px 14px;
}
.kpi-label { font-size: 0.78rem; color: #64748b; font-weight: 600; }
.kpi-val { font-size: 1.4rem; color: #003781; font-weight: 800; margin-top: 4px; }
.kpi-sub { font-size: 0.74rem; color: #059669; margin-top: 2px; font-weight: 600; }
.source-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #0055b8;
    border-radius: 8px;
    padding: 12px 14px;
    font-size: 0.86rem;
    color: #0f172a;
    line-height: 1.5;
}
@media (max-width: 900px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .mcp-grid { grid-template-columns: 1fr; }
}
"""

APP_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "Segoe UI", "sans-serif"],
)


# ---------------------------------------------------------------------------
# Helper Render HTML & Format Transparansi
# ---------------------------------------------------------------------------

def _render_status_banner(
    stage_label: str,
    detail: str,
    model_used: str = PRIMARY_MODEL,
    turn_count: int = 0,
    ood_triggered: bool = False,
) -> str:
    """Merender banner status eksekusi agen real-time."""
    badge_cls = "pill-warn" if ood_triggered else ("pill-run" if "Menalar" in stage_label or "Memanggil" in stage_label or "Mengalirkan" in stage_label else "pill-ok")
    if "Galat" in stage_label or "Error" in stage_label:
        badge_cls = "pill-err"
    return (
        f"<div class='status-bar-card'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'>"
        f"<div><span class='pill {badge_cls}'>{html.escape(stage_label)}</span> "
        f"<strong style='margin-left:6px;'>{html.escape(detail)}</strong></div>"
        f"<div style='font-size:0.78rem;color:#475569;'>"
        f"Model: <code>{html.escape(model_used)}</code> · Turn Sesi: <b>{turn_count}</b>"
        f"</div></div></div>"
    )


def _format_details_trace(trace_steps: list[dict[str, Any]], trace_raw: list[str]) -> str:
    """Membentuk blok <details> HTML ringkas dan transparan untuk disematkan pada pesan Chatbot."""
    if not trace_steps and not trace_raw:
        return ""

    lines: list[str] = []
    if trace_steps:
        for st in trace_steps:
            it = st.get("iteration", "?")
            action = st.get("action", "-")
            status = st.get("status", "ok")
            lat = st.get("latency_ms", 0.0)
            thought = (st.get("thought") or "").strip()
            args = st.get("args") or {}
            obs = (st.get("observation") or "").strip()
            if len(obs) > 360:
                obs = obs[:360] + "..."
            lines.append(f"Iterasi {it} [{action} | {status} | {lat} ms]")
            if thought:
                lines.append(f"  Thought: {thought}")
            if args:
                lines.append(f"  Action Args: {args}")
            if obs:
                lines.append(f"  Observation: {obs}")
            lines.append("")
        summary_label = f"🔍 Jejak Penalaran Agen (ReAct Trace — {len(trace_steps)} langkah)"
    else:
        lines = trace_raw
        summary_label = "🔍 Jejak Penalaran Agen (ReAct Trace)"

    body = html.escape("\n".join(lines).strip())
    return (
        f"<details>\n"
        f"<summary><strong>{html.escape(summary_label)}</strong></summary>\n\n"
        f"<pre style='white-space:pre-wrap;font-size:0.80rem;background:#f8fafc;padding:10px;border-radius:8px;border:1px solid #e2e8f0;color:#0f172a;'>{body}</pre>\n"
        f"</details>"
    )


def _format_trace_markdown(trace_steps: list[dict[str, Any]], trace_raw: list[str]) -> str:
    """Memformat jejak penalaran ReAct secara terstruktur untuk panel gr.Accordion."""
    if not trace_steps and not trace_raw:
        return "*Belum ada jejak penalaran pada sesi ini. Ajukan pertanyaan untuk melihat siklus Thought → Action → Observation.*"

    if not trace_steps:
        return "```text\n" + "\n".join(trace_raw) + "\n```"

    sections: list[str] = []
    for st in trace_steps:
        it = st.get("iteration", "?")
        action = st.get("action", "-")
        tool_type = st.get("tool_type", "-")
        status = st.get("status", "success")
        lat = st.get("latency_ms", 0.0)
        icon = "✅" if status == "success" else ("🛡️" if status == "ood" else "⚠️")
        thought = st.get("thought") or "-"
        args = st.get("args") or {}
        obs = st.get("observation") or "-"
        if len(obs) > 550:
            obs = obs[:550] + "\n... [terpotong untuk ringkas]"

        sections.append(
            f"#### {icon} Iterasi {it} — `{action}` ({tool_type}, {lat} ms)\n"
            f"- **Thought:** {thought}\n"
            f"- **Arguments:** `{args}`\n"
            f"- **Observation:**\n```text\n{obs}\n```"
        )
    return "\n\n---\n\n".join(sections)


def _render_mcp_status_html(
    health: Optional[dict[str, Any]],
    mcp_calls: list[dict[str, Any]],
    active_tool: Optional[str] = None,
) -> tuple[str, pd.DataFrame]:
    """Merender kartu indikator status MCP Tools & subsistem serta tabel telemetri panggilan alat."""
    health = health or {}
    mcp_ok = health.get("mcp_ok", True)
    chroma_ok = health.get("chroma_ok", True)
    chroma_count = health.get("chroma_count", 205)
    sqlite_ok = health.get("sqlite_ok", True)
    sqlite_count = health.get("sqlite_count", 4)
    latency = health.get("mcp_latency_ms", 0.0)
    api_present = health.get("api_key_present", bool(os.environ.get("GEMINI_API_KEY")))

    call_status_by_tool: dict[str, dict[str, Any]] = {}
    for c in mcp_calls:
        call_status_by_tool[c["tool_name"]] = c

    cards_html: list[str] = []
    for tool_name, desc in ALL_MCP_TOOLS:
        last_call = call_status_by_tool.get(tool_name)
        if active_tool == tool_name:
            cls = "active"
            badge = "<span class='pill pill-run'>RUNNING</span>"
            meta = "Sedang mengeksekusi..."
        elif last_call:
            st = last_call.get("status", "success")
            cls = "ok" if st == "success" else "err"
            pill_cls = "pill-ok" if st == "success" else "pill-warn"
            badge = f"<span class='pill {pill_cls}'>{html.escape(st.upper())}</span>"
            meta = f"{last_call.get('latency_ms', 0.0)} ms · {html.escape(last_call.get('timestamp', ''))}"
        else:
            cls = "ok" if mcp_ok else "err"
            badge = "<span class='pill pill-idle'>READY</span>"
            meta = desc
        cards_html.append(
            f"<div class='mcp-item {cls}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;gap:4px;'>"
            f"<code>{html.escape(tool_name)}</code>{badge}</div>"
            f"<div style='color:#475569;margin-top:4px;font-size:0.74rem;'>{meta}</div>"
            f"</div>"
        )

    # Tambahkan status RAG ChromaDB
    rag_call = call_status_by_tool.get("cari_sop_internal")
    if active_tool == "cari_sop_internal":
        rag_cls, rag_badge, rag_meta = "active", "<span class='pill pill-run'>QUERYING</span>", "Mencari SOP ChromaDB..."
    elif rag_call:
        st = rag_call.get("status", "success")
        rag_cls = "ok" if st == "success" else "err"
        pill_cls = "pill-ok" if st == "success" else "pill-warn"
        rag_badge = f"<span class='pill {pill_cls}'>{html.escape(st.upper())}</span>"
        rag_meta = f"{rag_call.get('latency_ms', 0.0)} ms · {chroma_count} chunk"
    else:
        rag_cls = "ok" if chroma_ok else "err"
        rag_badge = "<span class='pill pill-ok'>INDEXED</span>" if chroma_ok else "<span class='pill pill-err'>OFFLINE</span>"
        rag_meta = f"ChromaDB cosine ({chroma_count} chunk)"

    cards_html.append(
        f"<div class='mcp-item {rag_cls}'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<code>cari_sop_internal</code>{rag_badge}</div>"
        f"<div style='color:#475569;margin-top:4px;font-size:0.74rem;'>{rag_meta}</div>"
        f"</div>"
    )

    # Tambahkan status SQLite & API
    db_cls = "ok" if sqlite_ok else "err"
    db_badge = f"<span class='pill {'pill-ok' if sqlite_ok else 'pill-err'}'>{'ONLINE' if sqlite_ok else 'ERROR'}</span>"
    api_badge = f"<span class='pill {'pill-ok' if api_present else 'pill-warn'}'>{'KEY SET' if api_present else 'NO KEY'}</span>"
    cards_html.append(
        f"<div class='mcp-item {db_cls}'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<code>SQLite & Gemini</code>{api_badge}</div>"
        f"<div style='color:#475569;margin-top:4px;font-size:0.74rem;'>"
        f"DB: {sqlite_count} klaim {db_badge} · MCP probe: {latency} ms</div>"
        f"</div>"
    )

    summary_html = (
        f"<div class='panel-card'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<strong style='color:#003781;font-size:0.92rem;'>🔌 Status FastMCP Server & Alat</strong>"
        f"<span class='pill {'pill-ok' if mcp_ok else 'pill-err'}'>{'STDIO TERHUBUNG' if mcp_ok else 'CEK SERVER'}</span>"
        f"</div>"
        f"<div class='mcp-grid'>{''.join(cards_html)}</div>"
        f"</div>"
    )

    if mcp_calls:
        df_calls = pd.DataFrame(
            [
                {
                    "Iter": c.get("iteration"),
                    "Alat": c.get("tool_name"),
                    "Tipe": c.get("tool_type"),
                    "Status": c.get("status"),
                    "Latensi (ms)": c.get("latency_ms"),
                    "Ringkasan": c.get("summary"),
                }
                for c in mcp_calls
            ]
        )
    else:
        df_calls = pd.DataFrame(
            columns=["Iter", "Alat", "Tipe", "Status", "Latensi (ms)", "Ringkasan"]
        )

    return summary_html, df_calls


def _render_sources_panel(
    sources: list[dict[str, Any]],
    ood_triggered: bool,
    selected_label: Optional[str] = None,
) -> tuple[str, Any, str]:
    """Menyiapkan ringkasan panel Grounded Sources, pilihan dropdown interaktif, dan isi kutipan."""
    if ood_triggered and not sources:
        header_html = (
            "<div class='panel-card' style='border-left:4px solid #f59e0b;'>"
            "<span class='pill pill-warn'>🛡️ SAFE REFUSAL AKTIF (OOD)</span>"
            "<p style='margin:8px 0 0 0;font-size:0.84rem;color:#334155;'>"
            "Skor kemiripan semantik berada di bawah ambang batas <code>OOD_THRESHOLD</code>. "
            "Agen menolak menjawab di luar domain SOP Allianz tanpa mengarang fakta.</p></div>"
        )
        return header_html, gr.update(choices=[], value=None), "*Tidak ada dokumen SOP yang lolos ambang batas relevansi.*"

    if not sources:
        header_html = (
            "<div class='panel-card'>"
            "<span class='pill pill-idle'>MENUNGGU KUERI SOP</span>"
            "<p style='margin:8px 0 0 0;font-size:0.84rem;color:#475569;'>"
            "Kutipan dokumen SOP terhubung (<i>grounded sources</i>) akan tampil otomatis di sini saat agen memanggil RAG ChromaDB.</p></div>"
        )
        return header_html, gr.update(choices=[], value=None), "*Belum ada kutipan dokumen SOP yang diambil.*"

    labels: list[str] = []
    source_map: dict[str, dict[str, Any]] = {}
    for idx, ch in enumerate(sources, start=1):
        label = f"{idx}. {ch['source']} | {ch['section']} (Sim: {ch['similarity']:.2f})"
        labels.append(label)
        source_map[label] = ch

    chosen_label = selected_label if selected_label in source_map else labels[0]
    chosen = source_map[chosen_label]

    header_html = (
        f"<div class='panel-card' style='border-left:4px solid #10b981;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<strong style='color:#003781;font-size:0.90rem;'>📚 Kutipan Tervalidasi ({len(sources)} Chunk)</strong>"
        f"<span class='pill pill-ok'>GROUNDED SOP</span>"
        f"</div>"
        f"<p style='margin:6px 0 0 0;font-size:0.79rem;color:#475569;'>"
        f"Pilih sumber di bawah untuk meninjau potongan teks SOP asli beserta skor cosine similarity.</p></div>"
    )

    preview_html = (
        f"<div class='source-box'>"
        f"<div style='display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:8px;'>"
        f"<span><strong>Dokumen:</strong> <code>{html.escape(chosen['source'])}</code></span>"
        f"<span class='pill pill-ok'>Cosine Sim: {chosen['similarity']:.4f}</span>"
        f"</div>"
        f"<div style='font-size:0.80rem;color:#475569;margin-bottom:8px;'>"
        f"<strong>Bagian:</strong> {html.escape(chosen['section'])} · "
        f"<strong>Chunk ID:</strong> <code>{html.escape(chosen['chunk_id'])}</code>"
        f"</div>"
        f"<div style='white-space:pre-wrap;font-size:0.84rem;color:#0f172a;'>{html.escape(chosen['text'])}</div>"
        f"</div>"
    )

    return header_html, gr.update(choices=labels, value=chosen_label), preview_html


def _on_select_source(selected_label: str, sources: list[dict[str, Any]], ood_triggered: bool) -> str:
    """Memperbarui pratinjau dokumen SOP ketika pengguna memilih sumber sitasi berbeda."""
    _, _, preview_html = _render_sources_panel(sources or [], ood_triggered, selected_label=selected_label)
    return preview_html


# ---------------------------------------------------------------------------
# Handler Chat Streaming & Manajemen Sesi Multi-Turn
# ---------------------------------------------------------------------------

async def handle_chat_stream(
    user_message: str,
    chatbot_messages: list[dict[str, Any]],
    session_turns: list[dict[str, Any]],
    health_state: dict[str, Any],
    model_choice: str,
    ood_threshold: float,
    max_iterations: int,
    embed_details_in_chat: bool,
    api_key_override: str,
) -> AsyncIterator[tuple[Any, ...]]:
    """
    Generator streaming Gradio untuk dialog AI Copilot multi-turn.
    Mengalirkan progres ReAct, token jawaban final, grounded sources, dan status MCP secara live.
    """
    clean_query = (user_message or "").strip()
    if not clean_query:
        status_html = _render_status_banner("Input Kosong", "Masukkan pertanyaan terlebih dahulu.", model_choice, len(session_turns) // 2)
        yield (
            "",
            chatbot_messages,
            session_turns,
            [],
            [],
            False,
            status_html,
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )
        return

    updated_chat = list(chatbot_messages or [])
    updated_chat.append({"role": "user", "content": clean_query})
    updated_chat.append({"role": "assistant", "content": "⏳ *Menghubungkan ke agen ReAct, RAG ChromaDB, dan FastMCP...*"})

    preferred = None if model_choice.startswith("Auto") else model_choice
    resolved_key = (api_key_override or "").strip() or os.environ.get("GEMINI_API_KEY", "")

    turn_num = (len(session_turns) // 2) + 1
    mcp_html, df_mcp = _render_mcp_status_html(health_state, [])
    src_head, src_drop, src_prev = _render_sources_panel([], False)

    yield (
        "",
        updated_chat,
        session_turns,
        [],
        [],
        False,
        _render_status_banner("Inisialisasi", "Memulai siklus ReAct...", preferred or PRIMARY_MODEL, turn_num),
        mcp_html,
        df_mcp,
        src_head,
        src_drop,
        src_prev,
        "*Menunggu iterasi penalaran pertama...*",
    )

    last_sources: list[dict[str, Any]] = []
    last_calls: list[dict[str, Any]] = []
    last_ood = False
    final_answer = ""
    last_trace_steps: list[dict[str, Any]] = []
    last_trace_raw: list[str] = []
    used_model = preferred or PRIMARY_MODEL

    try:
        async for event in stream_react_agent(
            user_query=clean_query,
            chat_history=session_turns,
            max_iterations=int(max_iterations),
            api_key=resolved_key,
            preferred_model=preferred,
            ood_threshold=float(ood_threshold),
        ):
            stage = event.get("stage", "thinking")
            used_model = event.get("model_used", used_model)
            last_sources = event.get("sources", [])
            last_calls = event.get("mcp_calls", [])
            last_ood = bool(event.get("ood_triggered", False))
            last_trace_steps = event.get("trace_steps", [])
            last_trace_raw = event.get("trace", [])
            active_tool = event.get("tool_name") if stage == "tool_start" else None

            mcp_html, df_mcp = _render_mcp_status_html(health_state, last_calls, active_tool=active_tool)
            src_head, src_drop, src_prev = _render_sources_panel(last_sources, last_ood)
            trace_md = _format_trace_markdown(last_trace_steps, last_trace_raw)

            if stage == "answer_token":
                final_answer = event.get("partial_answer", "")
                details_block = _format_details_trace(last_trace_steps, last_trace_raw) if (embed_details_in_chat and (last_trace_steps or last_trace_raw)) else ""
                bubble = f"{details_block}\n\n{final_answer}".strip() if details_block else final_answer
                updated_chat[-1] = {"role": "assistant", "content": bubble or "⏳ *Menyusun jawaban...*"}
                stage_label = "Mengalirkan Jawaban"
            elif stage == "done":
                final_answer = event.get("partial_answer", "")
                details_block = _format_details_trace(last_trace_steps, last_trace_raw) if (embed_details_in_chat and (last_trace_steps or last_trace_raw)) else ""
                bubble = f"{details_block}\n\n{final_answer}".strip() if details_block else final_answer
                updated_chat[-1] = {"role": "assistant", "content": bubble}
                stage_label = "Selesai" if not last_ood else "Safe Refusal (OOD)"
            else:
                status_text = event.get("status_text", "Memproses...")
                live_trace_preview = _format_details_trace(last_trace_steps, last_trace_raw) if (embed_details_in_chat and last_trace_steps) else ""
                progress_line = f"⏳ *{status_text}*"
                updated_chat[-1] = {
                    "role": "assistant",
                    "content": f"{live_trace_preview}\n\n{progress_line}".strip() if live_trace_preview else progress_line,
                }
                stage_label = "Memanggil Alat" if stage == "tool_start" else ("Hasil Alat" if stage == "tool_result" else "Menalar")

            status_html = _render_status_banner(
                stage_label,
                event.get("status_text", ""),
                used_model,
                turn_num,
                ood_triggered=last_ood,
            )

            yield (
                "",
                updated_chat,
                session_turns,
                last_sources,
                last_calls,
                last_ood,
                status_html,
                mcp_html,
                df_mcp,
                src_head,
                src_drop,
                src_prev,
                trace_md,
            )

        new_session = list(session_turns or [])
        new_session.append({"role": "user", "content": clean_query})
        new_session.append({"role": "assistant", "content": final_answer})

        yield (
            "",
            updated_chat,
            new_session,
            last_sources,
            last_calls,
            last_ood,
            _render_status_banner("Selesai" if not last_ood else "Safe Refusal (OOD)", f"Jawaban selesai dalam {len(last_trace_steps)} langkah.", used_model, turn_num, ood_triggered=last_ood),
            mcp_html,
            df_mcp,
            src_head,
            src_drop,
            src_prev,
            _format_trace_markdown(last_trace_steps, last_trace_raw),
        )

    except Exception as exc:
        err_msg = (
            f"⚠️ **Terjadi kendala saat memproses permintaan:** `{exc}`\n\n"
            "Pastikan `GEMINI_API_KEY` valid di environment variable atau isi melalui panel **⚙️ Kontrol Human-Agency & Sesi**."
        )
        updated_chat[-1] = {"role": "assistant", "content": err_msg}
        mcp_html, df_mcp = _render_mcp_status_html(health_state, last_calls)
        src_head, src_drop, src_prev = _render_sources_panel(last_sources, last_ood)
        yield (
            "",
            updated_chat,
            session_turns,
            last_sources,
            last_calls,
            last_ood,
            _render_status_banner("Galat Sistem", str(exc)[:140], used_model, turn_num),
            mcp_html,
            df_mcp,
            src_head,
            src_drop,
            src_prev,
            _format_trace_markdown(last_trace_steps, last_trace_raw),
        )


def reset_session(health_state: dict[str, Any]) -> tuple[Any, ...]:
    """Mengatur ulang riwayat percakapan multi-turn dan panel transparansi."""
    init_chat = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    mcp_html, df_mcp = _render_mcp_status_html(health_state, [])
    src_head, src_drop, src_prev = _render_sources_panel([], False)
    status_html = _render_status_banner("Sesi Baru Siap", "Konteks percakapan multi-turn telah direset.", PRIMARY_MODEL, 0)
    return (
        "",
        init_chat,
        [],
        [],
        [],
        False,
        status_html,
        mcp_html,
        df_mcp,
        src_head,
        src_drop,
        src_prev,
        "*Belum ada jejak penalaran pada sesi ini.*",
    )


def export_audit_transcript(
    session_turns: list[dict[str, Any]],
    last_sources: list[dict[str, Any]],
    last_calls: list[dict[str, Any]],
) -> Optional[str]:
    """Menghasilkan file laporan audit sesi multi-turn (.md) untuk diunduh pengguna."""
    lines = [
        "# Laporan Audit Sesi — Allianz Claim AI Copilot",
        f"- **Waktu Ekspor:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Total Giliran Dialog:** {len(session_turns) // 2}",
        "",
        "## Riwayat Percakapan Multi-Turn",
    ]
    if not session_turns:
        lines.append("_Belum ada percakapan._")
    else:
        for idx, msg in enumerate(session_turns, start=1):
            role = "Pengguna" if msg.get("role") == "user" else "AI Copilot"
            lines.append(f"### {idx}. {role}\n{msg.get('content', '')}\n")

    lines.append("## Telemetri Alat MCP & RAG (Turn Terakhir)")
    if last_calls:
        for c in last_calls:
            lines.append(
                f"- Iterasi {c.get('iteration')}: `{c.get('tool_name')}` ({c.get('tool_type')}) "
                f"→ **{c.get('status')}** ({c.get('latency_ms')} ms) — {c.get('summary')}"
            )
    else:
        lines.append("_Tidak ada panggilan alat pada turn terakhir._")

    lines.append("\n## Grounded Sources (Turn Terakhir)")
    if last_sources:
        for s in last_sources:
            lines.append(f"- `{s['source']}` | {s['section']} (Sim: {s['similarity']:.4f})")
    else:
        lines.append("_Tidak ada chunk SOP terlampir pada turn terakhir._")

    out_path = Path(tempfile.gettempdir()) / f"audit_sesi_allianz_{int(time.time())}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path)


async def refresh_health_state() -> tuple[dict[str, Any], str, str]:
    """Menjalankan probe langsung ke ChromaDB, SQLite, dan FastMCP Server."""
    health = await probe_system_health()
    mcp_html, _ = _render_mcp_status_html(health, [])
    banner = _render_status_banner(
        "Sistem Siap" if health.get("mcp_ok") and health.get("chroma_ok") else "Perlu Perhatian",
        f"ChromaDB: {health.get('chroma_count', 0)} chunk · SQLite: {health.get('sqlite_count', 0)} klaim · "
        f"MCP Tools: {len(health.get('mcp_tools', []))} aktif ({health.get('mcp_latency_ms', 0)} ms)",
        PRIMARY_MODEL,
        0,
    )
    return health, mcp_html, banner


# ---------------------------------------------------------------------------
# Handler Pipeline Milestone 1, 2, 3 & 4
# ---------------------------------------------------------------------------

def run_m1_ucs_simulation(start_node: str, goal_node: str) -> tuple[str, pd.DataFrame]:
    """Menjalankan algoritma Uniform Cost Search (Milestone 1) untuk simulator web."""
    res = hitung_rute_ucs(start_node, goal_node)
    if res.get("status") != "success":
        return f"⚠️ **Gagal:** {res.get('message', 'Rute tidak ditemukan.')}", pd.DataFrame()

    optimal_time = res["total_waktu_menit"]
    rute = res["rute_optimal"]
    steps = rute.split(" -> ")
    rows = []
    cumulative = 0
    for i in range(len(steps) - 1):
        u, v = steps[i], steps[i + 1]
        w = GRAPH_ALLIANZ[u][v]
        cumulative += w
        rows.append({"Langkah": i + 1, "Dari Tahap": u, "Ke Tahap": v, "Durasi (Menit)": w, "Kumulatif (Menit)": cumulative})

    comparison = ""
    if start_node == "Pengajuan" and goal_node == "Pencairan":
        comparison = (
            "\n\n**Perbandingan Efisiensi Bisnis:**\n"
            "- Jalur Konvensional (`Pengajuan -> Verifikasi_RS -> Persetujuan -> Pencairan`): **40 menit**\n"
            f"- Jalur Optimal UCS (`{rute}`): **{optimal_time} menit** *(lebih cepat 25% / hemat 10 menit)*"
        )

    summary_md = (
        f"### ✅ Rute Optimal Ditemukan (Uniform Cost Search)\n"
        f"- **Jalur Tercepat:** `{rute}`\n"
        f"- **Total Estimasi Durasi:** **{optimal_time} menit** ({len(steps) - 1} transisi tahap)"
        f"{comparison}"
    )
    return summary_md, pd.DataFrame(rows)


def run_m2_scheduler(skala: str, metode: str) -> tuple[str, pd.DataFrame]:
    """Menjalankan solver penjadwalan staf verifikator klaim (Milestone 2: CSP AC-3+MRV / GA)."""
    is_small = "Kecil" in skala
    problem = generate_allianz_problem_small() if is_small else generate_allianz_problem_large()

    if "CSP" in metode:
        assignment, stats = CSPSolver(problem).solve(use_ac3=True)
        algo_label = "CSP (AC-3 + Backtracking MRV + LCV)"
    else:
        assignment, stats = GASolver(problem, pop_size=60, generations=50, random_seed=42).solve()
        algo_label = "Genetic Algorithm (Tournament + Elitism)"

    solved = stats.get("solved", False)
    exec_ms = stats.get("execution_time_ms", 0.0)
    extra = (
        f"- **Nodes Expanded:** `{stats.get('nodes_expanded')}` | **Backtracks:** `{stats.get('backtracks_count')}`"
        if "CSP" in metode
        else f"- **Best Fitness:** `{stats.get('best_fitness', 0):.2f}` | **Hard Violations:** `{stats.get('final_hard_violations')}`"
    )

    summary_md = (
        f"### {'✅ Solusi Jadwal Sah Ditemukan' if solved else '⚠️ Solusi Belum Konvergen Penuh'}\n"
        f"- **Algoritma:** {algo_label}\n"
        f"- **Skala Masalah:** {len(problem.variables)} slot penugasan ({problem.days} hari × {len(problem.shifts)} shift × {len(problem.stages)} tahap), {len(problem.all_staff)} staf verifikator\n"
        f"- **Waktu Konvergensi:** **{exec_ms} ms**\n"
        f"{extra}"
    )

    rows = []
    if assignment:
        for var in sorted(assignment, key=lambda v: (v.day, v.shift, v.stage)):
            staff = assignment[var]
            rows.append(
                {
                    "Hari": f"Hari {var.day}",
                    "Shift": var.shift,
                    "Tahap Verifikasi": var.stage,
                    "ID Staf": staff.id,
                    "Nama Evaluator": staff.name,
                    "Max Shift/Minggu": staff.max_shifts_per_week,
                    "Preferensi Shift": staff.preferred_shift or "-",
                }
            )
    return summary_md, pd.DataFrame(rows)


def run_m3_rag_inspector(query: str, top_k: int, threshold: float) -> tuple[str, pd.DataFrame]:
    """Menjalankan pencarian semantik langsung pada ChromaDB (Milestone 3) beserta uji ambang OOD."""
    if not query or not query.strip():
        return "⚠️ Masukkan kueri pencarian SOP terlebih dahulu.", pd.DataFrame()

    res = cari_sop_terstruktur(query=query.strip(), n_results=int(top_k), threshold=float(threshold))
    top_sim = res.get("top_similarity", 0.0)
    if res.get("is_ood"):
        summary = (
            f"### 🛡️ Keputusan: OUT-OF-DOMAIN (Ditolak)\n"
            f"- **Top Cosine Similarity:** `{top_sim:.4f}` < Ambang Batas `{threshold:.2f}`\n"
            f"- **Pesan Sistem:** {res.get('text')}"
        )
        return summary, pd.DataFrame(columns=["Chunk ID", "Dokumen Sumber", "Bagian", "Cosine Sim", "Cuplikan Teks"])

    rows = [
        {
            "Chunk ID": c["chunk_id"],
            "Dokumen Sumber": c["source"],
            "Bagian": c["section"],
            "Cosine Sim": c["similarity"],
            "Cuplikan Teks": c["text"][:280] + ("..." if len(c["text"]) > 280 else ""),
        }
        for c in res.get("chunks", [])
    ]
    summary = (
        f"### ✅ Keputusan: IN-DOMAIN ({len(rows)} Chunk Lolos Ambang Batas)\n"
        f"- **Top Cosine Similarity:** `{top_sim:.4f}` ≥ Ambang Batas `{threshold:.2f}`\n"
        f"- **Koleksi ChromaDB:** `{COLLECTION_NAME}`"
    )
    return summary, pd.DataFrame(rows)


def load_claims_table(status_filter: str = "Semua") -> tuple[pd.DataFrame, str, Any]:
    """Memuat tabel klaim operasional dari SQLite beserta HTML KPI dan grafik distribusi."""
    with _get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT no_klaim, nasabah, jenis, status, polis_aktif, limit_tahunan, klaim_diajukan
            FROM klaim
            ORDER BY no_klaim DESC
            """
        ).fetchall()

    raw_df = pd.DataFrame([dict(r) for r in rows])
    total_klaim = len(raw_df)
    total_nominal = int(raw_df["klaim_diajukan"].sum()) if not raw_df.empty else 0
    aktif_count = int(raw_df["polis_aktif"].sum()) if not raw_df.empty else 0
    audit_count = int((raw_df["status"] == "Audit Fraud").sum()) if not raw_df.empty else 0

    kpi_html = (
        "<div class='kpi-grid'>"
        f"<div class='kpi-box'><div class='kpi-label'>Total Klaim SQLite</div><div class='kpi-val'>{total_klaim}</div><div class='kpi-sub'>data/klaim.db</div></div>"
        f"<div class='kpi-box'><div class='kpi-label'>Polis Aktif</div><div class='kpi-val'>{aktif_count}/{total_klaim}</div><div class='kpi-sub'>Terverifikasi</div></div>"
        f"<div class='kpi-box'><div class='kpi-label'>Antrean Audit Fraud</div><div class='kpi-val'>{audit_count}</div><div class='kpi-sub'>Perlu Tinjauan HITL</div></div>"
        f"<div class='kpi-box'><div class='kpi-label'>Total Pengajuan</div><div class='kpi-val'>Rp {total_nominal:,.0f}</div><div class='kpi-sub'>Akumulasi Aktif</div></div>"
        "</div>"
    ).replace(",", ".")

    if not raw_df.empty and status_filter != "Semua":
        filtered = raw_df[raw_df["status"] == status_filter].copy()
    else:
        filtered = raw_df.copy()

    if not filtered.empty:
        display_df = pd.DataFrame(
            {
                "No. Klaim": filtered["no_klaim"],
                "Nasabah": filtered["nasabah"],
                "Jenis": filtered["jenis"],
                "Nominal Diajukan": filtered["klaim_diajukan"].apply(lambda x: f"Rp {x:,.0f}".replace(",", ".")),
                "Limit Tahunan": filtered["limit_tahunan"].apply(lambda x: f"Rp {x:,.0f}".replace(",", ".")),
                "Status": filtered["status"],
                "Status Polis": filtered["polis_aktif"].apply(lambda v: "Aktif" if v == 1 else "Tidak Aktif"),
            }
        )
    else:
        display_df = pd.DataFrame(
            columns=["No. Klaim", "Nasabah", "Jenis", "Nominal Diajukan", "Limit Tahunan", "Status", "Status Polis"]
        )

    if not raw_df.empty:
        status_counts = raw_df["status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Jumlah"]
        fig = px.pie(
            status_counts,
            values="Jumlah",
            names="Status",
            hole=0.55,
            title="Distribusi Status Klaim Operasional",
            color_discrete_sequence=["#003781", "#0055b8", "#007ab3", "#f59e0b", "#10b981"],
        )
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="white")
    else:
        fig = px.pie(title="Data Kosong")

    return display_df, kpi_html, fig


def update_claim_status_hitl(no_klaim: str, new_status: str, catatan: str) -> tuple[str, pd.DataFrame, str, Any]:
    """Memperbarui status klaim di SQLite melalui keputusan Human-in-the-Loop."""
    clean_id = (no_klaim or "").strip().upper()
    if not clean_id or not new_status:
        df, kpi, fig = load_claims_table("Semua")
        return "⚠️ Pilih nomor klaim dan status tujuan terlebih dahulu.", df, kpi, fig

    with _get_db_connection() as conn:
        cur = conn.execute("UPDATE klaim SET status = ? WHERE no_klaim = ?", (new_status, clean_id))
        conn.commit()
        updated = cur.rowcount

    df, kpi, fig = load_claims_table("Semua")
    if updated == 0:
        return f"⚠️ Klaim `{clean_id}` tidak ditemukan di SQLite.", df, kpi, fig

    note_txt = f" (Catatan petugas: {catatan.strip()})" if catatan and catatan.strip() else ""
    return f"✅ Keputusan HITL disimpan: `{clean_id}` → **{new_status}**{note_txt}", df, kpi, fig


def reset_claims_seed_hitl() -> tuple[str, pd.DataFrame, str, Any]:
    """Mengembalikan 4 data klaim awal ke kondisi seed standar untuk demo."""
    with _get_db_connection() as conn:
        conn.execute("DELETE FROM klaim")
        conn.executemany(
            """
            INSERT INTO klaim (no_klaim, nasabah, jenis, status, polis_aktif, limit_tahunan, klaim_diajukan)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            INITIAL_KLAIM_SEED,
        )
        conn.commit()
    df, kpi, fig = load_claims_table("Semua")
    return "🔄 Database SQLite `data/klaim.db` berhasil dipulihkan ke 4 data seed standar.", df, kpi, fig


def _load_sop_catalog_df() -> pd.DataFrame:
    """Membaca daftar file dokumen korpus SOP yang tersedia di data/corpus."""
    if not CORPUS_DIR.exists():
        return pd.DataFrame(columns=["No", "Nama Berkas SOP", "Ukuran (Byte)"])
    files = sorted(CORPUS_DIR.glob("*.txt"))
    return pd.DataFrame(
        [
            {"No": idx, "Nama Berkas SOP": p.name, "Ukuran (Byte)": p.stat().st_size}
            for idx, p in enumerate(files, start=1)
        ]
    )


# ---------------------------------------------------------------------------
# Konstruksi Antarmuka Gradio (gr.Blocks & gr.Chatbot)
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    """Membangun antarmuka Gradio lengkap Milestone 1 s.d. Milestone 5."""
    initial_claims_df, initial_kpi_html, initial_fig = load_claims_table("Semua")
    claim_ids = initial_claims_df["No. Klaim"].tolist() if not initial_claims_df.empty else ["CL-2026-0487"]
    sop_catalog_df = _load_sop_catalog_df()
    initial_mcp_html, initial_mcp_df = _render_mcp_status_html(
        {
            "mcp_ok": True,
            "chroma_ok": True,
            "chroma_count": 205,
            "sqlite_ok": True,
            "sqlite_count": len(claim_ids),
            "mcp_latency_ms": 0.0,
            "api_key_present": bool(os.environ.get("GEMINI_API_KEY")),
        },
        [],
    )
    initial_src_head, _, initial_src_prev = _render_sources_panel([], False)

    with gr.Blocks(title="Allianz Claim AI Copilot — Milestone 5", analytics_enabled=False, fill_width=True) as blocks:
        # State sesi multi-turn & transparansi
        session_state = gr.State([])
        sources_state = gr.State([])
        calls_state = gr.State([])
        ood_state = gr.State(False)
        health_state = gr.State({})

        gr.HTML(
            """
            <div class="allianz-hero">
                <h1>Allianz Claim AI Copilot 🛡️ — Sistem Orkestrasi Verifikasi Klaim Cerdas</h1>
                <p>Purwarupa Antarmuka Web Interaktif (Milestone 5) · Integrasi End-to-End Milestone 1 s.d. Milestone 4</p>
                <div class="hero-badges">
                    <span class="hero-badge">M1: Uniform Cost Search</span>
                    <span class="hero-badge">M2: CSP AC-3 + MRV &amp; GA</span>
                    <span class="hero-badge">M3: ChromaDB RAG (205 Chunk SOP)</span>
                    <span class="hero-badge">M4: ReAct Agent + FastMCP SQLite</span>
                    <span class="hero-badge">M5: Gradio Streaming &amp; Human-Agency</span>
                </div>
            </div>
            """
        )

        with gr.Tabs():
            # ===============================================================
            # TAB 1: AI COPILOT & TRANSPARANSI REAL-TIME
            # ===============================================================
            with gr.Tab("🤖 AI Copilot & Transparansi ReAct"):
                status_banner = gr.HTML(
                    _render_status_banner(
                        "Sistem Siap",
                        "Masukkan pertanyaan verifikasi klaim atau pilih skenario cepat di bawah.",
                        PRIMARY_MODEL,
                        0,
                    )
                )

                with gr.Row(equal_height=False):
                    # Kolom Kiri: Area Dialog Multi-Turn + Streaming
                    with gr.Column(scale=7, min_width=420):
                        chatbot = gr.Chatbot(
                            value=[{"role": "assistant", "content": WELCOME_MESSAGE}],
                            label="Dialog Interaktif Allianz AI Copilot (Multi-Turn)",
                            height=480,
                            resizable=True,
                            sanitize_html=False,
                            allow_tags=True,
                            buttons=["copy", "copy_all"],
                        )

                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder="Ketik pertanyaan (contoh: Cek status CL-2026-0487 & estimasi 80%)...",
                                label="Pesan Pengguna",
                                show_label=False,
                                scale=7,
                                lines=1,
                            )
                            send_btn = gr.Button("Kirim 🚀", variant="primary", scale=2)
                            stop_btn = gr.Button("⏹️ Hentikan", variant="stop", scale=1)
                            reset_btn = gr.Button("🔄 Sesi Baru", variant="secondary", scale=2)

                        gr.Markdown("##### ⚡ Skenario Bisnis Cepat (Klik untuk Mengisi & Menguji)")
                        with gr.Row():
                            btn_s1 = gr.Button("1. Multi-Langkah (M1+M3+M4)", size="sm")
                            btn_s2 = gr.Button("2. Lanjutan Multi-Turn (90%)", size="sm")
                            btn_s3 = gr.Button("3. Uji Self-Correction (0487)", size="sm")
                            btn_s4 = gr.Button("4. Audit Fraud + Jadwal CSP", size="sm")
                            btn_s5 = gr.Button("5. Uji Safe Refusal (STNK)", size="sm")

                    # Kolom Kanan: Transparansi (MCP Status, Grounded Sources, Accordion ReAct, HITL)
                    with gr.Column(scale=5, min_width=360):
                        mcp_status_html = gr.HTML(initial_mcp_html)
                        with gr.Row():
                            probe_btn = gr.Button("🔄 Cek Kesehatan MCP & Subsistem", size="sm", variant="secondary")
                            export_btn = gr.DownloadButton("📥 Ekspor Log Audit (.md)", size="sm", variant="secondary")

                        with gr.Accordion("📊 Telemetri Eksekusi Alat (MCP & RAG)", open=False):
                            mcp_calls_df = gr.Dataframe(
                                value=initial_mcp_df,
                                interactive=False,
                                wrap=True,
                                max_height=220,
                            )

                        sources_header_html = gr.HTML(initial_src_head)
                        source_selector = gr.Dropdown(
                            choices=[],
                            value=None,
                            label="Pilih Dokumen Rujukan (Grounded Source)",
                            interactive=True,
                        )
                        source_preview_html = gr.HTML(initial_src_prev)

                        with gr.Accordion("🧠 Accordion Jejak Pemikiran Agen (ReAct Thought Trace)", open=False):
                            trace_markdown = gr.Markdown(
                                "*Belum ada jejak penalaran pada sesi ini. Ajukan pertanyaan untuk melihat siklus Thought → Action → Observation.*"
                            )

                        with gr.Accordion("⚙️ Kontrol Human-Agency & Konfigurasi Sesi", open=False):
                            model_dropdown = gr.Dropdown(
                                choices=[
                                    "Auto (gemini-2.5-flash + fallback)",
                                    "gemini-2.5-flash",
                                    "gemini-3.5-flash",
                                    "gemini-3.5-flash-lite",
                                ],
                                value="Auto (gemini-2.5-flash + fallback)",
                                label="Model LLM Gemini",
                            )
                            ood_slider = gr.Slider(
                                minimum=0.30,
                                maximum=0.75,
                                step=0.05,
                                value=OOD_THRESHOLD,
                                label="Ambang Batas Out-of-Domain (OOD Threshold)",
                            )
                            max_iter_slider = gr.Slider(
                                minimum=3,
                                maximum=15,
                                step=1,
                                value=10,
                                label="Maksimum Iterasi ReAct",
                            )
                            embed_details_chk = gr.Checkbox(
                                value=True,
                                label="Sematkan Accordion <details> Jejak Penalaran di dalam Chat",
                            )
                            api_key_box = gr.Textbox(
                                value="",
                                type="password",
                                label="Override GEMINI_API_KEY (Opsional per sesi)",
                                placeholder="Kosongkan jika sudah diset di environment variable",
                            )

            # ===============================================================
            # TAB 2: MILESTONE 1 — OPTIMASI RUTE UCS
            # ===============================================================
            with gr.Tab("🧭 M1: Optimasi Rute (UCS)"):
                gr.Markdown(
                    "### Simulator Pencarian Jalur Verifikasi Optimal — Uniform Cost Search (Milestone 1)\n"
                    "Menghitung rute biaya/waktu minimum antar tahap verifikasi klaim Allianz."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        ucs_nodes = list(GRAPH_ALLIANZ.keys())
                        m1_start = gr.Dropdown(choices=ucs_nodes, value="Pengajuan", label="Tahap Awal")
                        m1_goal = gr.Dropdown(choices=ucs_nodes, value="Pencairan", label="Tahap Tujuan")
                        m1_run_btn = gr.Button("Hitung Rute Optimal UCS 🚀", variant="primary")
                        m1_result_md = gr.Markdown("*Klik tombol untuk menghitung rute optimal UCS.*")
                        m1_steps_df = gr.Dataframe(interactive=False, label="Rincian Transisi Tahap Optimal")
                    with gr.Column(scale=5):
                        if GRAPH_IMAGE_PATH.exists():
                            gr.Image(
                                value=str(GRAPH_IMAGE_PATH),
                                label="Visualisasi Graf Ruang Keadaan Allianz (graph_alianz.png)",
                                interactive=False,
                            )
                        else:
                            gr.Markdown("*Berkas `graph_alianz.png` tidak ditemukan di direktori utama.*")

            # ===============================================================
            # TAB 3: MILESTONE 2 — PENJADWALAN VERIFIKATOR (CSP AC-3+MRV & GA)
            # ===============================================================
            with gr.Tab("📅 M2: Penjadwalan (CSP & GA)"):
                gr.Markdown(
                    "### Pemecahan Batasan Penugasan Evaluator Klaim (Milestone 2)\n"
                    "Mengoptimasi alokasi staf berdasarkan kualifikasi tahap, eksklusivitas shift, masa istirahat malam-ke-pagi, dan kapasitas beban kerja mingguan."
                )
                with gr.Row():
                    m2_scale = gr.Radio(
                        choices=[
                            "Skala Kecil (3 Hari, 24 Slot, 8 Staf)",
                            "Skala Besar (7 Hari, 84 Slot, 24 Staf)",
                        ],
                        value="Skala Kecil (3 Hari, 24 Slot, 8 Staf)",
                        label="Skala Masalah",
                    )
                    m2_method = gr.Radio(
                        choices=[
                            "CSP (AC-3 + Backtracking MRV)",
                            "Genetic Algorithm (Elitism)",
                        ],
                        value="CSP (AC-3 + Backtracking MRV)",
                        label="Algoritma Solver",
                    )
                m2_run_btn = gr.Button("Jalankan Optimasi Penjadwalan 📅", variant="primary")
                m2_summary_md = gr.Markdown("*Klik tombol di atas untuk menjalankan solver CSP/GA.*")
                m2_schedule_df = gr.Dataframe(interactive=False, wrap=True, max_height=380, label="Hasil Jadwal Penugasan Evaluator")

            # ===============================================================
            # TAB 4: MILESTONE 3 & 4 — RAG INSPECTOR, SQLITE & HITL REVIEW
            # ===============================================================
            with gr.Tab("📚 M3 & M4: RAG SOP & Data Klaim"):
                m4_kpi_html = gr.HTML(initial_kpi_html)
                with gr.Row():
                    with gr.Column(scale=6):
                        gr.Markdown("### 📋 Database Klaim Operasional (`data/klaim.db`)")
                        status_opts = ["Semua"] + sorted(initial_claims_df["Status"].unique().tolist()) if not initial_claims_df.empty else ["Semua"]
                        m4_filter = gr.Dropdown(choices=status_opts, value="Semua", label="Filter Status Klaim")
                        m4_claims_df = gr.Dataframe(value=initial_claims_df, interactive=False, wrap=True, max_height=260)

                        gr.Markdown("#### ✋ Keputusan Human-in-the-Loop (Pembaruan Status Klaim)")
                        with gr.Row():
                            hitl_claim_id = gr.Dropdown(choices=claim_ids, value=claim_ids[0], label="No. Klaim", allow_custom_value=True)
                            hitl_new_status = gr.Dropdown(
                                choices=["Dalam Proses", "Audit Fraud", "Disetujui - Siap Pencairan", "Selesai", "Ditolak"],
                                value="Disetujui - Siap Pencairan",
                                label="Status Baru",
                            )
                        hitl_note = gr.Textbox(label="Catatan Verifikator (Opsional)", placeholder="Misal: Dokumen RS & polis tervalidasi")
                        with gr.Row():
                            hitl_save_btn = gr.Button("Simpan Keputusan HITL ✅", variant="primary")
                            hitl_reset_btn = gr.Button("Reset Seed Awal 🔄", variant="secondary")
                        hitl_feedback_md = gr.Markdown("")

                    with gr.Column(scale=6):
                        m4_plot = gr.Plot(value=initial_fig, label="Distribusi Status Klaim")
                        gr.Markdown("### 🔍 RAG Semantic Search & OOD Inspector (Milestone 3)")
                        m3_query = gr.Textbox(
                            value="syarat pengajuan klaim rawat inap dan batas waktu",
                            label="Kueri Uji Pencarian Semantik ChromaDB",
                        )
                        with gr.Row():
                            m3_topk = gr.Slider(1, 6, value=3, step=1, label="Top-K Chunk")
                            m3_thresh = gr.Slider(0.30, 0.75, value=OOD_THRESHOLD, step=0.05, label="Ambang OOD")
                        m3_search_btn = gr.Button("Cari di ChromaDB (205 Chunk) 🔎", variant="primary")
                        m3_summary_md = gr.Markdown("")
                        m3_results_df = gr.Dataframe(interactive=False, wrap=True, max_height=240)

                        with gr.Accordion(f"📂 Daftar Korpus SOP ({len(sop_catalog_df)} Berkas di data/corpus)", open=False):
                            gr.Dataframe(value=sop_catalog_df, interactive=False, max_height=220)

        # -------------------------------------------------------------------
        # Wiring Event Handler
        # -------------------------------------------------------------------
        chat_outputs = [
            msg_input,
            chatbot,
            session_state,
            sources_state,
            calls_state,
            ood_state,
            status_banner,
            mcp_status_html,
            mcp_calls_df,
            sources_header_html,
            source_selector,
            source_preview_html,
            trace_markdown,
        ]
        chat_inputs = [
            msg_input,
            chatbot,
            session_state,
            health_state,
            model_dropdown,
            ood_slider,
            max_iter_slider,
            embed_details_chk,
            api_key_box,
        ]

        send_event = send_btn.click(
            fn=handle_chat_stream,
            inputs=chat_inputs,
            outputs=chat_outputs,
        )
        enter_event = msg_input.submit(
            fn=handle_chat_stream,
            inputs=chat_inputs,
            outputs=chat_outputs,
        )
        stop_btn.click(fn=None, inputs=None, outputs=None, cancels=[send_event, enter_event])

        reset_btn.click(
            fn=reset_session,
            inputs=[health_state],
            outputs=chat_outputs,
            cancels=[send_event, enter_event],
        )

        btn_s1.click(lambda: QUICK_SCENARIOS["s1"], outputs=msg_input)
        btn_s2.click(lambda: QUICK_SCENARIOS["s2"], outputs=msg_input)
        btn_s3.click(lambda: QUICK_SCENARIOS["s3"], outputs=msg_input)
        btn_s4.click(lambda: QUICK_SCENARIOS["s4"], outputs=msg_input)
        btn_s5.click(lambda: QUICK_SCENARIOS["s5"], outputs=msg_input)

        source_selector.change(
            fn=_on_select_source,
            inputs=[source_selector, sources_state, ood_state],
            outputs=[source_preview_html],
        )

        probe_btn.click(
            fn=refresh_health_state,
            inputs=None,
            outputs=[health_state, mcp_status_html, status_banner],
        )

        export_btn.click(
            fn=export_audit_transcript,
            inputs=[session_state, sources_state, calls_state],
            outputs=[export_btn],
        )

        # Tab Milestone 1, 2, 3, 4
        m1_run_btn.click(fn=run_m1_ucs_simulation, inputs=[m1_start, m1_goal], outputs=[m1_result_md, m1_steps_df])
        m2_run_btn.click(fn=run_m2_scheduler, inputs=[m2_scale, m2_method], outputs=[m2_summary_md, m2_schedule_df])
        m3_search_btn.click(fn=run_m3_rag_inspector, inputs=[m3_query, m3_topk, m3_thresh], outputs=[m3_summary_md, m3_results_df])

        m4_filter.change(fn=load_claims_table, inputs=[m4_filter], outputs=[m4_claims_df, m4_kpi_html, m4_plot])
        hitl_save_btn.click(
            fn=update_claim_status_hitl,
            inputs=[hitl_claim_id, hitl_new_status, hitl_note],
            outputs=[hitl_feedback_md, m4_claims_df, m4_kpi_html, m4_plot],
        )
        hitl_reset_btn.click(
            fn=reset_claims_seed_hitl,
            inputs=None,
            outputs=[hitl_feedback_md, m4_claims_df, m4_kpi_html, m4_plot],
        )

        blocks.load(fn=refresh_health_state, inputs=None, outputs=[health_state, mcp_status_html, status_banner])

    return blocks


demo = build_app()


def main() -> None:
    """Meluncurkan server web Gradio secara lokal."""
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue().launch(
        server_name=server_name,
        server_port=server_port,
        theme=APP_THEME,
        css=APP_CSS,
        show_error=True,
    )


if __name__ == "__main__":
    main()
