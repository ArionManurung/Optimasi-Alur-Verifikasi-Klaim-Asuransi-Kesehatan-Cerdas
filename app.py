"""
Aplikasi Web Interaktif Berbasis Gradio (Milestone 5) — Allianz Claim AI Copilot.
Mengemas seluruh pipeline sistem agen cerdas (Milestone 1 s.d. Milestone 4) ke dalam
antarmuka gr.Blocks & gr.Chatbot yang bersih, intuitif bagi pengguna bisnis,
dengan streaming token, grounded sources interaktif, accordion jejak penalaran
(<details> & gr.Accordion), indikator status alat MCP, manajemen sesi multi-turn,
serta kontrol Human-in-the-Loop.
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
    start_background_rag_warmup,
    stream_react_agent,
)
from mcp_server import (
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
    ("cek_status_klaim", "Cek Status Klaim (Database)"),
    ("hitung_estimasi_manfaat", "Hitung Estimasi Pencairan"),
    ("hitung_rute_ucs", "Cari Rute Verifikasi Tercepat"),
    ("alokasi_jadwal_verifikator", "Susun Jadwal Tim Evaluator"),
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
    "Halo! Saya **Allianz Claim AI Copilot**.\n\n"
    "Silakan tanyakan apa saja terkait **status klaim nasabah**, **estimasi pencairan manfaat**, "
    "**alur verifikasi tercepat**, **penjadwalan tim evaluator**, atau **aturan SOP klaim**.\n\n"
    "💡 *Tips cepat: klik salah satu contoh pertanyaan di bawah kotak pesan untuk langsung mencoba.*"
)

APP_CSS = """
@keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.82); }
}
:root {
    --ui-bg: #f4f7fb;
    --ui-card: #ffffff;
    --ui-card-alt: #f8fafc;
    --ui-border: #cbd5e1;
    --ui-text: #0f172a;
    --ui-text-body: #1e293b;
    --ui-muted: #475569;
    --ui-accent: #003781;
    --ui-code-bg: #e8eef7;
    --ui-code-text: #003781;
    --ui-tab-bg: #e9eff7;
    --ui-tab-text: #334155;
    --ui-tab-hover-bg: #dbeafe;
    --ui-tab-active-bg: #ffffff;
    --ui-tab-active-text: #003781;
    --ui-guide-bg: #eef4fc;
    --ui-guide-border: #bfdbfe;
    --ui-mcp-ok-bg: #ecfdf5;
    --ui-mcp-ok-border: #10b981;
    --ui-mcp-run-bg: #eff6ff;
    --ui-mcp-run-border: #2563eb;
    --ui-mcp-err-bg: #fffbeb;
    --ui-mcp-err-border: #f59e0b;
    --ui-chip-bg: #f1f5f9;
    --ui-btn-bg: #ffffff;
    --ui-btn-border: #bfdbfe;
    --ui-btn-text: #003781;
    --ui-btn-hover: #eff6ff;
}
:root.dark, body.dark, .dark {
    --ui-bg: #0b1220;
    --ui-card: #111827;
    --ui-card-alt: #1e293b;
    --ui-border: #334155;
    --ui-text: #f1f5f9;
    --ui-text-body: #e2e8f0;
    --ui-muted: #94a3b8;
    --ui-accent: #60a5fa;
    --ui-code-bg: #1e293b;
    --ui-code-text: #93c5fd;
    --ui-tab-bg: #1e293b;
    --ui-tab-text: #cbd5e1;
    --ui-tab-hover-bg: #273549;
    --ui-tab-active-bg: #111827;
    --ui-tab-active-text: #60a5fa;
    --ui-guide-bg: #172554;
    --ui-guide-border: #1d4ed8;
    --ui-mcp-ok-bg: #052e16;
    --ui-mcp-ok-border: #10b981;
    --ui-mcp-run-bg: #172554;
    --ui-mcp-run-border: #3b82f6;
    --ui-mcp-err-bg: #451a03;
    --ui-mcp-err-border: #f59e0b;
    --ui-chip-bg: #1e293b;
    --ui-btn-bg: #1e293b;
    --ui-btn-border: #3b82f6;
    --ui-btn-text: #93c5fd;
    --ui-btn-hover: #1e3a8a;
}
.gradio-container {
    background: var(--ui-bg) !important;
    color: var(--ui-text) !important;
}
.tab-nav, [role="tablist"] {
    border-bottom: 1px solid var(--ui-border) !important;
    gap: 6px !important;
    background: transparent !important;
}
.tab-nav button, [role="tab"] {
    color: var(--ui-tab-text) !important;
    background: var(--ui-tab-bg) !important;
    border: 1px solid var(--ui-border) !important;
    border-bottom: none !important;
    border-radius: 9px 9px 0 0 !important;
    font-weight: 600 !important;
    padding: 8px 14px !important;
    opacity: 1 !important;
}
.tab-nav button:hover, [role="tab"]:hover {
    color: var(--ui-tab-active-text) !important;
    background: var(--ui-tab-hover-bg) !important;
}
.tab-nav button.selected, [role="tab"][aria-selected="true"] {
    color: var(--ui-tab-active-text) !important;
    background: var(--ui-tab-active-bg) !important;
    border-color: var(--ui-border) !important;
    border-bottom: 3px solid var(--ui-accent) !important;
    font-weight: 800 !important;
}
.prose, .prose *, .md, .md * {
    color: var(--ui-text);
}
.prose code, .md code, .status-bar-card code, .panel-card code, .mcp-item code, .source-box code, .react-details code {
    background: var(--ui-code-bg) !important;
    color: var(--ui-code-text) !important;
    padding: 1px 6px !important;
    border-radius: 5px !important;
    font-weight: 600 !important;
}
.allianz-hero {
    background: linear-gradient(135deg, #00285e 0%, #003781 60%, #005eb8 100%);
    color: #ffffff !important;
    padding: 16px 22px;
    border-radius: 14px;
    box-shadow: 0 6px 20px rgba(0, 55, 129, 0.18);
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
}
.allianz-hero h1 {
    margin: 0;
    font-size: 1.38rem;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.01em;
}
.allianz-hero p {
    margin: 4px 0 0 0;
    color: #dbeafe !important;
    font-size: 0.88rem;
}
.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.30);
    color: #ffffff !important;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
}
.status-bar-card {
    background: var(--ui-card);
    border: 1px solid var(--ui-border);
    border-left: 4px solid var(--ui-accent);
    border-radius: 10px;
    padding: 9px 14px;
    font-size: 0.86rem;
    color: var(--ui-text-body) !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
    margin-bottom: 6px;
}
.status-bar-card strong, .status-bar-card div, .status-bar-card b {
    color: var(--ui-text-body);
}
.status-meta, .muted-subtext {
    font-size: 0.78rem;
    color: var(--ui-muted) !important;
}
.card-title-accent {
    color: var(--ui-accent) !important;
    font-size: 0.90rem;
}
.live-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: #3b82f6;
    margin-right: 6px;
    animation: pulseDot 1.1s infinite ease-in-out;
    vertical-align: middle;
}
.panel-card {
    background: var(--ui-card);
    border: 1px solid var(--ui-border);
    border-radius: 12px;
    padding: 13px 15px;
    color: var(--ui-text) !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
}
.panel-card p, .panel-card strong, .panel-card div {
    color: var(--ui-text-body);
}
.guide-note {
    background: var(--ui-guide-bg);
    border: 1px solid var(--ui-guide-border);
    border-radius: 10px;
    padding: 10px 14px;
    font-size: 0.85rem;
    color: var(--ui-text-body) !important;
    margin-bottom: 8px;
}
.guide-note b, .guide-note strong {
    color: var(--ui-accent) !important;
}
.quick-prompts-wrap {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    margin-top: 2px;
}
.quick-prompts-wrap > button {
    flex: 0 1 auto !important;
    width: auto !important;
    min-width: fit-content !important;
    border-radius: 999px !important;
    font-size: 0.80rem !important;
    padding: 5px 12px !important;
    background: var(--ui-btn-bg) !important;
    color: var(--ui-btn-text) !important;
    border: 1px solid var(--ui-btn-border) !important;
}
.quick-prompts-wrap > button:hover {
    background: var(--ui-btn-hover) !important;
}
.mcp-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-top: 10px;
}
.mcp-item {
    border: 1px solid var(--ui-border);
    border-radius: 9px;
    padding: 9px 11px;
    background: var(--ui-card-alt);
    font-size: 0.79rem;
    color: var(--ui-text-body) !important;
    transition: border-color 0.2s ease, background-color 0.2s ease;
}
.mcp-meta {
    color: var(--ui-muted) !important;
    margin-top: 4px;
    font-size: 0.74rem;
}
.mcp-item.active {
    border-color: var(--ui-mcp-run-border);
    background: var(--ui-mcp-run-bg);
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.16);
}
.mcp-item.ok {
    border-color: var(--ui-mcp-ok-border);
    background: var(--ui-mcp-ok-bg);
}
.mcp-item.err {
    border-color: var(--ui-mcp-err-border);
    background: var(--ui-mcp-err-bg);
}
.mcp-trail {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px dashed var(--ui-border);
}
.mcp-trail-chip {
    background: var(--ui-chip-bg);
    border: 1px solid var(--ui-border);
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 0.73rem;
    color: var(--ui-text-body) !important;
}
.pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.01em;
}
.pill-ok { background: #d1fae5; color: #065f46 !important; }
.pill-run { background: #dbeafe; color: #1e40af !important; }
.pill-warn { background: #fef3c7; color: #92400e !important; }
.pill-err { background: #fee2e2; color: #991b1b !important; }
.pill-idle { background: #e2e8f0; color: #334155 !important; }
.dark .pill-ok { background: #064e3b; color: #a7f3d0 !important; }
.dark .pill-run { background: #1e3a8a; color: #bfdbfe !important; }
.dark .pill-warn { background: #78350f; color: #fde68a !important; }
.dark .pill-err { background: #7f1d1d; color: #fecaca !important; }
.dark .pill-idle { background: #334155; color: #e2e8f0 !important; }
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 12px;
}
.kpi-box {
    background: var(--ui-card);
    border: 1px solid var(--ui-border);
    border-top: 4px solid var(--ui-accent);
    border-radius: 10px;
    padding: 12px 14px;
}
.kpi-label { font-size: 0.78rem; color: var(--ui-muted) !important; font-weight: 600; }
.kpi-val { font-size: 1.35rem; color: var(--ui-accent) !important; font-weight: 800; margin-top: 4px; }
.kpi-sub { font-size: 0.74rem; color: #10b981 !important; margin-top: 2px; font-weight: 600; }
.source-box {
    background: var(--ui-card-alt);
    border: 1px solid var(--ui-border);
    border-left: 4px solid var(--ui-accent);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 0.85rem;
    color: var(--ui-text) !important;
    line-height: 1.55;
}
.source-excerpt-body {
    white-space: pre-wrap;
    font-size: 0.83rem;
    color: var(--ui-text) !important;
    background: var(--ui-card);
    padding: 10px;
    border-radius: 8px;
    border: 1px solid var(--ui-border);
}
.sim-bar-track {
    width: 100%;
    height: 6px;
    background: var(--ui-border);
    border-radius: 999px;
    overflow: hidden;
    margin: 6px 0 9px 0;
}
.sim-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #0055b8 0%, #10b981 100%);
    border-radius: 999px;
}
.react-details {
    background: var(--ui-card-alt);
    border: 1px solid var(--ui-border);
    border-left: 3px solid var(--ui-accent);
    border-radius: 9px;
    padding: 7px 11px;
    margin-bottom: 8px;
    color: var(--ui-text) !important;
}
.react-details summary {
    cursor: pointer;
    font-weight: 700;
    font-size: 0.82rem;
    color: var(--ui-accent) !important;
    user-select: none;
}
.react-step-card {
    background: var(--ui-card);
    border: 1px solid var(--ui-border);
    border-radius: 8px;
    padding: 8px 10px;
    margin-top: 8px;
    font-size: 0.79rem;
    color: var(--ui-text-body) !important;
}
.react-step-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
    font-weight: 700;
    color: var(--ui-text) !important;
}
.react-step-obs {
    background: var(--ui-chip-bg);
    border-radius: 6px;
    padding: 6px 8px;
    margin-top: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.74rem;
    white-space: pre-wrap;
    color: var(--ui-text-body) !important;
}
.answer-divider {
    border: 0;
    border-top: 1px solid var(--ui-border);
    margin: 9px 0;
}
@media (max-width: 1024px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .mcp-grid { grid-template-columns: 1fr; }
}
"""

APP_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "Segoe UI", "sans-serif"],
).set(
    body_background_fill="#f4f7fb",
    body_background_fill_dark="#0b1220",
    body_text_color="#0f172a",
    body_text_color_dark="#f1f5f9",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#94a3b8",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#111827",
    background_fill_secondary="#f8fafc",
    background_fill_secondary_dark="#1e293b",
    border_color_primary="#cbd5e1",
    border_color_primary_dark="#334155",
    block_background_fill="#ffffff",
    block_background_fill_dark="#111827",
    block_border_color="#cbd5e1",
    block_border_color_dark="#334155",
    block_label_background_fill="#eff6ff",
    block_label_background_fill_dark="#1e3a8a",
    block_label_text_color="#003781",
    block_label_text_color_dark="#dbeafe",
    block_title_text_color="#003781",
    block_title_text_color_dark="#93c5fd",
    input_background_fill="#ffffff",
    input_background_fill_dark="#0f172a",
    input_border_color="#cbd5e1",
    input_border_color_dark="#334155",
    input_placeholder_color="#64748b",
    input_placeholder_color_dark="#94a3b8",
    panel_background_fill="#f8fafc",
    panel_background_fill_dark="#111827",
    panel_border_color="#cbd5e1",
    panel_border_color_dark="#334155",
    code_background_fill="#e8eef7",
    code_background_fill_dark="#1e293b",
    table_even_background_fill="#ffffff",
    table_even_background_fill_dark="#111827",
    table_odd_background_fill="#f8fafc",
    table_odd_background_fill_dark="#1e293b",
    table_text_color="#0f172a",
    table_text_color_dark="#f1f5f9",
    accordion_text_color="#0f172a",
    accordion_text_color_dark="#f1f5f9",
    checkbox_label_background_fill="#ffffff",
    checkbox_label_background_fill_dark="#1e293b",
    checkbox_label_text_color="#0f172a",
    checkbox_label_text_color_dark="#f1f5f9",
    button_primary_background_fill="#003781",
    button_primary_background_fill_dark="#1d4ed8",
    button_primary_background_fill_hover="#0055b8",
    button_primary_background_fill_hover_dark="#2563eb",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_dark="#1e293b",
    button_secondary_border_color="#cbd5e1",
    button_secondary_border_color_dark="#475569",
    button_secondary_text_color="#1e293b",
    button_secondary_text_color_dark="#f1f5f9",
    button_secondary_background_fill_hover="#eff6ff",
    button_secondary_background_fill_hover_dark="#334155",
    button_secondary_text_color_hover="#003781",
    button_secondary_text_color_hover_dark="#93c5fd",
)

TOGGLE_THEME_JS = """
() => {
    const isDark = document.documentElement.classList.toggle('dark');
    document.body.classList.toggle('dark', isDark);
}
"""


# ---------------------------------------------------------------------------
# Helper Render HTML & Format Transparansi
# ---------------------------------------------------------------------------

def _is_active_stage(stage_label: str) -> bool:
    """Menentukan apakah agen sedang aktif memproses permintaan."""
    lowered = stage_label.lower()
    return any(k in lowered for k in ("menalar", "memanggil", "mengalirkan", "inisialisasi", "menghubungkan"))


def _render_status_banner(
    stage_label: str,
    detail: str,
    model_used: str = PRIMARY_MODEL,
    turn_count: int = 0,
    ood_triggered: bool = False,
    mcp_calls: Optional[list[dict[str, Any]]] = None,
    mcp_ok: bool = True,
) -> str:
    """Merender banner status ringkas yang selalu terlihat oleh pengguna."""
    active = _is_active_stage(stage_label)
    if "Galat" in stage_label or "Error" in stage_label:
        badge_cls = "pill-err"
    elif ood_triggered or "Dihentikan" in stage_label or "Perlu Perhatian" in stage_label or "Kosong" in stage_label:
        badge_cls = "pill-warn"
    elif active:
        badge_cls = "pill-run"
    else:
        badge_cls = "pill-ok"

    dot_html = "<span class='live-dot'></span>" if active else ""
    calls_info = ""
    if mcp_calls:
        tool_names = " → ".join(html.escape(str(c.get("tool_name", ""))) for c in mcp_calls[-3:])
        calls_info = f" · Alat: <code>{tool_names}</code>"
    mcp_dot = "🟢 MCP Online" if mcp_ok else "🟡 Cek MCP"

    return (
        f"<div class='status-bar-card'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'>"
        f"<div>{dot_html}<span class='pill {badge_cls}'>{html.escape(stage_label)}</span> "
        f"<strong style='margin-left:6px;'>{html.escape(detail)}</strong></div>"
        f"<div class='status-meta'>"
        f"{mcp_dot}{calls_info} · Percakapan: <b>{turn_count}</b> · <code>{html.escape(model_used)}</code>"
        f"</div></div></div>"
    )


def _format_details_trace(trace_steps: list[dict[str, Any]], trace_raw: list[str]) -> str:
    """Membentuk blok <details> HTML ringkas dan terpisah rapi untuk pesan gr.Chatbot."""
    if not trace_steps and not trace_raw:
        return ""

    if trace_steps:
        step_cards: list[str] = []
        for st in trace_steps:
            it = html.escape(str(st.get("iteration", "?")))
            action = html.escape(str(st.get("action", "-")))
            tool_type = html.escape(str(st.get("tool_type", "-")))
            status = str(st.get("status", "success"))
            lat = st.get("latency_ms", 0.0)
            pill_cls = "pill-ok" if status == "success" else ("pill-warn" if status in ("ood", "not_found") else "pill-err")
            thought = html.escape((st.get("thought") or "-").strip())
            args = st.get("args") or {}
            obs = (st.get("observation") or "-").strip()
            if len(obs) > 360:
                obs = obs[:360] + "..."
            args_html = f"<div><strong>Argumen:</strong> <code>{html.escape(str(args))}</code></div>" if args else ""
            step_cards.append(
                f"<div class='react-step-card'>"
                f"<div class='react-step-head'>"
                f"<span>Langkah {it} · <code>{action}</code> <span style='color:#64748b;font-weight:500;'>({tool_type})</span></span>"
                f"<span><span class='pill {pill_cls}'>{html.escape(status.upper())}</span> "
                f"<span style='color:#64748b;font-size:0.72rem;margin-left:4px;'>{lat} ms</span></span>"
                f"</div>"
                f"<div><strong>Pemikiran:</strong> {thought}</div>"
                f"{args_html}"
                f"<div class='react-step-obs'><strong>Hasil Alat:</strong> {html.escape(obs)}</div>"
                f"</div>"
            )
        summary_label = f"🔍 Lihat langkah analisis AI ({len(trace_steps)} tahap)"
        inner_html = "".join(step_cards)
    else:
        summary_label = "🔍 Lihat langkah analisis AI"
        inner_html = f"<div class='react-step-obs'>{html.escape(chr(10).join(trace_raw).strip())}</div>"

    return (
        f"<details class='react-details'>"
        f"<summary>{html.escape(summary_label)}</summary>"
        f"{inner_html}"
        f"</details>"
    )


def _format_trace_markdown(trace_steps: list[dict[str, Any]], trace_raw: list[str]) -> str:
    """Memformat jejak penalaran ReAct secara terstruktur untuk panel Cara AI Berpikir."""
    if not trace_steps and not trace_raw:
        return "*Belum ada langkah analisis pada sesi ini. Kirim pertanyaan untuk melihat alur **Pemikiran → Aksi Alat → Hasil** secara bertahap.*"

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
            f"#### {icon} Langkah {it} — `{action}` ({tool_type}, {lat} ms)\n"
            f"- **Thought (Pemikiran):** {thought}\n"
            f"- **Action Args (Parameter):** `{args}`\n"
            f"- **Observation (Hasil):**\n```text\n{obs}\n```"
        )
    return "\n\n---\n\n".join(sections)


def _render_mcp_status_html(
    health: Optional[dict[str, Any]],
    mcp_calls: list[dict[str, Any]],
    active_tool: Optional[str] = None,
    exec_state: Optional[str] = None,
) -> tuple[str, pd.DataFrame]:
    """
    Merender indikator status server FastMCP (Online/Offline), status eksekusi alat
    (Idle / Memanggil Tool / Selesai / Error), status per-alat, serta riwayat panggilan pada respons ini.
    """
    health = health or {}
    mcp_ok = health.get("mcp_ok", True)
    chroma_ok = health.get("chroma_ok", True)
    chroma_count = health.get("chroma_count", 205)
    sqlite_ok = health.get("sqlite_ok", True)
    sqlite_count = health.get("sqlite_count", 4)
    latency = health.get("mcp_latency_ms", 0.0)
    api_present = health.get("api_key_present", bool(os.environ.get("GEMINI_API_KEY")))

    call_status_by_tool: dict[str, dict[str, Any]] = {}
    has_error_call = False
    for c in mcp_calls:
        call_status_by_tool[c["tool_name"]] = c
        if c.get("status") == "error":
            has_error_call = True

    if exec_state:
        exec_label = exec_state
        if "Error" in exec_state or "Gagal" in exec_state:
            exec_pill_cls = "pill-err"
        elif "Dihentikan" in exec_state:
            exec_pill_cls = "pill-warn"
        elif "Memanggil" in exec_state or "Menalar" in exec_state or "Menghubungkan" in exec_state:
            exec_pill_cls = "pill-run"
        elif "Selesai" in exec_state:
            exec_pill_cls = "pill-ok"
        else:
            exec_pill_cls = "pill-idle"
    elif active_tool:
        exec_label = f"Memanggil Tool: {active_tool}"
        exec_pill_cls = "pill-run"
    elif mcp_calls:
        if has_error_call:
            exec_label = f"Selesai dengan Koreksi ({len(mcp_calls)} panggilan)"
            exec_pill_cls = "pill-warn"
        else:
            exec_label = f"Selesai ({len(mcp_calls)} panggilan)"
            exec_pill_cls = "pill-ok"
    else:
        exec_label = "Idle"
        exec_pill_cls = "pill-idle"

    cards_html: list[str] = []
    for tool_name, friendly_desc in ALL_MCP_TOOLS:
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
            meta = friendly_desc
        cards_html.append(
            f"<div class='mcp-item {cls}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;gap:4px;'>"
            f"<code>{html.escape(tool_name)}</code>{badge}</div>"
            f"<div class='mcp-meta'>{meta}</div>"
            f"</div>"
        )

    rag_call = call_status_by_tool.get("cari_sop_internal")
    if active_tool == "cari_sop_internal":
        rag_cls, rag_badge, rag_meta = "active", "<span class='pill pill-run'>QUERYING</span>", "Mencari SOP ChromaDB..."
    elif rag_call:
        st = rag_call.get("status", "success")
        rag_cls = "ok" if st == "success" else "err"
        pill_cls = "pill-ok" if st == "success" else "pill-warn"
        rag_badge = f"<span class='pill {pill_cls}'>{html.escape(st.upper())}</span>"
        rag_meta = f"{rag_call.get('latency_ms', 0.0)} ms · {chroma_count} dokumen"
    else:
        rag_cls = "ok" if chroma_ok else "err"
        rag_badge = "<span class='pill pill-ok'>INDEXED</span>" if chroma_ok else "<span class='pill pill-err'>OFFLINE</span>"
        rag_meta = f"Pencari SOP ({chroma_count} chunk)"

    cards_html.append(
        f"<div class='mcp-item {rag_cls}'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<code>cari_sop_internal</code>{rag_badge}</div>"
        f"<div class='mcp-meta'>{rag_meta}</div>"
        f"</div>"
    )

    db_cls = "ok" if sqlite_ok else "err"
    db_badge = f"<span class='pill {'pill-ok' if sqlite_ok else 'pill-err'}'>{'ONLINE' if sqlite_ok else 'OFFLINE'}</span>"
    api_badge = f"<span class='pill {'pill-ok' if api_present else 'pill-warn'}'>{'KEY SET' if api_present else 'NO KEY'}</span>"
    cards_html.append(
        f"<div class='mcp-item {db_cls}'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<code>SQLite & Gemini</code>{api_badge}</div>"
        f"<div class='mcp-meta'>"
        f"DB: {sqlite_count} klaim {db_badge} · MCP: {latency} ms</div>"
        f"</div>"
    )

    trail_html = ""
    if mcp_calls:
        chips = []
        for idx, c in enumerate(mcp_calls, start=1):
            st = c.get("status", "success")
            mark = "✓" if st == "success" else ("🛡️" if st == "ood" else "!")
            chips.append(
                f"<span class='mcp-trail-chip'>"
                f"#{idx} <code>{html.escape(str(c.get('tool_name')))}</code> "
                f"({c.get('latency_ms', 0.0)} ms) {mark}"
                f"</span>"
            )
        trail_html = f"<div class='mcp-trail'><span class='muted-subtext' style='font-size:0.73rem;font-weight:600;align-self:center;'>Riwayat Respons:</span>{''.join(chips)}</div>"

    server_badge_cls = "pill-ok" if mcp_ok else "pill-err"
    server_badge_txt = "ONLINE (STDIO)" if mcp_ok else "OFFLINE / ERROR"

    summary_html = (
        f"<div class='panel-card'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;'>"
        f"<strong class='card-title-accent'>🔌 Status FastMCP Server &amp; Alat</strong>"
        f"<div style='display:flex;gap:6px;align-items:center;flex-wrap:wrap;'>"
        f"<span class='pill {exec_pill_cls}'>{html.escape(exec_label)}</span>"
        f"<span class='pill {server_badge_cls}'>{server_badge_txt}</span>"
        f"</div></div>"
        f"<div class='mcp-grid'>{''.join(cards_html)}</div>"
        f"{trail_html}"
        f"</div>"
    )

    if mcp_calls:
        df_calls = pd.DataFrame(
            [
                {
                    "Langkah": c.get("iteration"),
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
            columns=["Langkah", "Alat", "Tipe", "Status", "Latensi (ms)", "Ringkasan"]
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
            "<p class='muted-subtext' style='margin:7px 0 0 0;font-size:0.83rem;'>"
            "Pertanyaan ini berada di luar cakupan dokumen SOP asuransi Allianz, sehingga AI menolak menjawab tanpa mengarang fakta.</p></div>"
        )
        return header_html, gr.update(choices=[], value=None), "*Tidak ada dokumen SOP yang sesuai dengan topik pertanyaan.*"

    if not sources:
        header_html = (
            "<div class='panel-card'>"
            "<span class='pill pill-idle'>MENUNGGU PERTANYAAN SOP</span>"
            "<p class='muted-subtext' style='margin:7px 0 0 0;font-size:0.83rem;'>"
            "Saat AI merujuk aturan polis atau SOP Allianz, kutipan dokumen asli akan tampil di sini untuk Anda periksa.</p></div>"
        )
        return header_html, gr.update(choices=[], value=None), "*Belum ada kutipan SOP yang dipakai pada giliran percakapan ini.*"

    labels: list[str] = []
    source_map: dict[str, dict[str, Any]] = {}
    for idx, ch in enumerate(sources, start=1):
        label = f"{idx}. {ch['source']} | {ch['section']} (Relevansi: {ch['similarity']:.2f})"
        labels.append(label)
        source_map[label] = ch

    chosen_label = selected_label if selected_label in source_map else labels[0]
    chosen = source_map[chosen_label]
    sim_pct = max(0, min(100, int(round(float(chosen["similarity"]) * 100))))

    header_html = (
        f"<div class='panel-card' style='border-left:4px solid #10b981;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<strong class='card-title-accent'>📚 Kutipan SOP Terhubung ({len(sources)} Sumber)</strong>"
        f"<span class='pill pill-ok'>GROUNDED SOP</span>"
        f"</div>"
        f"<p class='muted-subtext' style='margin:5px 0 0 0;font-size:0.79rem;'>"
        f"Pilih salah satu rujukan di bawah untuk memeriksa teks SOP asli dan tingkat kemiripannya.</p></div>"
    )

    preview_html = (
        f"<div class='source-box'>"
        f"<div style='display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;margin-bottom:4px;'>"
        f"<span><strong>Dokumen:</strong> <code>{html.escape(chosen['source'])}</code></span>"
        f"<span class='pill pill-ok'>Skor Kemiripan: {chosen['similarity']:.4f} ({sim_pct}%)</span>"
        f"</div>"
        f"<div class='sim-bar-track'><div class='sim-bar-fill' style='width:{sim_pct}%;'></div></div>"
        f"<div class='muted-subtext' style='font-size:0.79rem;margin-bottom:8px;'>"
        f"<strong>Bagian:</strong> {html.escape(chosen['section'])} · "
        f"<strong>ID Chunk:</strong> <code>{html.escape(chosen['chunk_id'])}</code>"
        f"</div>"
        f"<div class='source-excerpt-body'>{html.escape(chosen['text'])}</div>"
        f"</div>"
    )

    return header_html, gr.update(choices=labels, value=chosen_label), preview_html


def _on_select_source(selected_label: str, sources: list[dict[str, Any]], ood_triggered: bool) -> str:
    """Memperbarui pratinjau dokumen SOP ketika pengguna memilih sumber sitasi berbeda."""
    try:
        _, _, preview_html = _render_sources_panel(sources or [], ood_triggered, selected_label=selected_label)
        return preview_html
    except Exception as exc:
        return f"<div class='source-box'>⚠️ Gagal memuat pratinjau sumber: {html.escape(str(exc))}</div>"


def _compose_assistant_bubble(details_block: str, body_text: str) -> str:
    """Menyusun konten gelembung asisten dengan pemisah visual jelas antara trace dan jawaban akhir."""
    if details_block and body_text:
        return f"{details_block}<hr class='answer-divider'/>\n\n{body_text}"
    return details_block or body_text


# ---------------------------------------------------------------------------
# Handler Chat Streaming, Stop Generation & Manajemen Sesi Multi-Turn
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
    turn_num = len(session_turns or []) // 2
    mcp_ok = (health_state or {}).get("mcp_ok", True)
    if not clean_query:
        status_html = _render_status_banner(
            "Input Kosong",
            "Ketik pertanyaan terlebih dahulu sebelum mengirim.",
            model_choice,
            turn_num,
            mcp_ok=mcp_ok,
        )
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
    updated_chat.append({"role": "assistant", "content": "⏳ *Sedang menyiapkan analisis & menghubungkan alat...*"})

    preferred = None if (model_choice or "").startswith("Auto") else model_choice
    resolved_key = (api_key_override or "").strip() or os.environ.get("GEMINI_API_KEY", "")

    next_turn = turn_num + 1
    mcp_html, df_mcp = _render_mcp_status_html(health_state, [], exec_state="Menghubungkan Server MCP...")
    src_head, src_drop, src_prev = _render_sources_panel([], False)

    yield (
        "",
        updated_chat,
        session_turns,
        [],
        [],
        False,
        _render_status_banner("Memulai", "Menghubungkan ke asisten AI & alat klaim...", preferred or PRIMARY_MODEL, next_turn, mcp_ok=mcp_ok),
        mcp_html,
        df_mcp,
        src_head,
        src_drop,
        src_prev,
        "*Menunggu langkah analisis pertama...*",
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

            if stage == "thinking":
                exec_state = f"Menalar (Langkah {event.get('iteration', 1)})"
            elif stage == "tool_start":
                exec_state = f"Memanggil Tool: {active_tool}"
            elif stage == "answer_token":
                exec_state = "Menyusun Jawaban Final"
            elif stage == "done":
                exec_state = f"Selesai ({len(last_calls)} panggilan)" if last_calls else "Selesai (Tanpa Tool)"
            else:
                exec_state = None

            mcp_html, df_mcp = _render_mcp_status_html(
                health_state,
                last_calls,
                active_tool=active_tool,
                exec_state=exec_state,
            )
            src_head, src_drop, src_prev = _render_sources_panel(last_sources, last_ood)
            trace_md = _format_trace_markdown(last_trace_steps, last_trace_raw)

            if stage == "answer_token":
                final_answer = event.get("partial_answer", "")
                details_block = (
                    _format_details_trace(last_trace_steps, last_trace_raw)
                    if (embed_details_in_chat and (last_trace_steps or last_trace_raw))
                    else ""
                )
                bubble = _compose_assistant_bubble(details_block, final_answer)
                updated_chat[-1] = {"role": "assistant", "content": bubble or "⏳ *Menyusun jawaban...*"}
                stage_label = "Mengalirkan Jawaban"
            elif stage == "done":
                final_answer = event.get("partial_answer", "")
                details_block = (
                    _format_details_trace(last_trace_steps, last_trace_raw)
                    if (embed_details_in_chat and (last_trace_steps or last_trace_raw))
                    else ""
                )
                bubble = _compose_assistant_bubble(details_block, final_answer)
                updated_chat[-1] = {"role": "assistant", "content": bubble}
                stage_label = "Selesai" if not last_ood else "Safe Refusal (OOD)"
            else:
                status_text = event.get("status_text", "Memproses...")
                live_trace_preview = (
                    _format_details_trace(last_trace_steps, last_trace_raw)
                    if (embed_details_in_chat and last_trace_steps)
                    else ""
                )
                progress_line = f"⏳ *{status_text}*"
                updated_chat[-1] = {
                    "role": "assistant",
                    "content": _compose_assistant_bubble(live_trace_preview, progress_line),
                }
                stage_label = "Memanggil Alat" if stage == "tool_start" else ("Hasil Alat" if stage == "tool_result" else "Menalar")

            status_html = _render_status_banner(
                stage_label,
                event.get("status_text", ""),
                used_model,
                next_turn,
                ood_triggered=last_ood,
                mcp_calls=last_calls,
                mcp_ok=mcp_ok,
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
        if final_answer.strip():
            new_session.append({"role": "user", "content": clean_query})
            new_session.append({"role": "assistant", "content": final_answer})

        final_exec = f"Selesai ({len(last_calls)} panggilan)" if last_calls else "Selesai (Tanpa Tool)"
        final_mcp_html, final_df_mcp = _render_mcp_status_html(health_state, last_calls, exec_state=final_exec)

        yield (
            "",
            updated_chat,
            new_session,
            last_sources,
            last_calls,
            last_ood,
            _render_status_banner(
                "Selesai" if not last_ood else "Safe Refusal (OOD)",
                f"Jawaban selesai dalam {len(last_trace_steps)} langkah.",
                used_model,
                len(new_session) // 2,
                ood_triggered=last_ood,
                mcp_calls=last_calls,
                mcp_ok=mcp_ok,
            ),
            final_mcp_html,
            final_df_mcp,
            src_head,
            src_drop,
            src_prev,
            _format_trace_markdown(last_trace_steps, last_trace_raw),
        )

    except asyncio.CancelledError:
        raise
    except Exception as exc:
        err_msg = (
            f"⚠️ **Terjadi kendala saat memproses permintaan:** `{exc}`\n\n"
            "Pastikan `GEMINI_API_KEY` valid di environment variable atau isi melalui tab **⚙️ Pengaturan** di panel kanan."
        )
        updated_chat[-1] = {"role": "assistant", "content": err_msg}
        mcp_html, df_mcp = _render_mcp_status_html(health_state, last_calls, exec_state="Error Eksekusi")
        src_head, src_drop, src_prev = _render_sources_panel(last_sources, last_ood)
        yield (
            "",
            updated_chat,
            session_turns,
            last_sources,
            last_calls,
            last_ood,
            _render_status_banner("Galat Sistem", str(exc)[:140], used_model, turn_num, mcp_calls=last_calls, mcp_ok=mcp_ok),
            mcp_html,
            df_mcp,
            src_head,
            src_drop,
            src_prev,
            _format_trace_markdown(last_trace_steps, last_trace_raw),
        )


def handle_stop_generation(
    chatbot_messages: list[dict[str, Any]],
    health_state: dict[str, Any],
    last_calls: list[dict[str, Any]],
    session_turns: list[dict[str, Any]],
    model_choice: str,
) -> tuple[list[dict[str, Any]], str, str, pd.DataFrame]:
    """Merapikan UI secara elegan ketika pengguna menekan tombol Hentikan (Human-in-the-Loop)."""
    updated_chat = list(chatbot_messages or [])
    if updated_chat and updated_chat[-1].get("role") == "assistant":
        content = str(updated_chat[-1].get("content", ""))
        if content.strip().startswith("⏳"):
            updated_chat[-1] = {"role": "assistant", "content": "> ⏹️ *Generasi respons dihentikan oleh pengguna.*"}
        elif "Generasi respons dihentikan oleh pengguna" not in content:
            updated_chat[-1] = {"role": "assistant", "content": f"{content}\n\n> ⏹️ *Generasi respons dihentikan oleh pengguna.*"}

    preferred = PRIMARY_MODEL if (model_choice or "").startswith("Auto") else (model_choice or PRIMARY_MODEL)
    turn_num = len(session_turns or []) // 2
    mcp_ok = (health_state or {}).get("mcp_ok", True)
    status_html = _render_status_banner(
        "Dihentikan Pengguna",
        "Generasi dihentikan. Anda dapat mengubah pertanyaan atau melanjutkan dialog.",
        preferred,
        turn_num,
        mcp_calls=last_calls,
        mcp_ok=mcp_ok,
    )
    mcp_html, df_mcp = _render_mcp_status_html(health_state, last_calls or [], active_tool=None, exec_state="Dihentikan")
    return updated_chat, status_html, mcp_html, df_mcp


def reset_session(health_state: dict[str, Any]) -> tuple[Any, ...]:
    """Mengatur ulang riwayat percakapan multi-turn dan panel transparansi."""
    init_chat = [{"role": "assistant", "content": WELCOME_MESSAGE}]
    mcp_ok = (health_state or {}).get("mcp_ok", True)
    mcp_html, df_mcp = _render_mcp_status_html(health_state, [], exec_state="Idle")
    src_head, src_drop, src_prev = _render_sources_panel([], False)
    status_html = _render_status_banner("Siap Membantu", "Sesi percakapan baru telah dimulai.", PRIMARY_MODEL, 0, mcp_ok=mcp_ok)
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
        "*Belum ada langkah analisis pada sesi ini. Kirim pertanyaan untuk melihat alur **Pemikiran → Aksi Alat → Hasil**.*",
    )


def export_audit_transcript(
    session_turns: list[dict[str, Any]],
    last_sources: list[dict[str, Any]],
    last_calls: list[dict[str, Any]],
) -> Optional[str]:
    """Menghasilkan file laporan audit sesi multi-turn (.md) untuk diunduh pengguna."""
    try:
        turns = session_turns or []
        sources = last_sources or []
        calls = last_calls or []

        lines = [
            "# Laporan Audit Sesi — Allianz Claim AI Copilot",
            f"- **Waktu Ekspor:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- **Total Giliran Dialog:** {len(turns) // 2}",
            "",
            "## Riwayat Percakapan Multi-Turn",
        ]
        if not turns:
            lines.append("_Belum ada percakapan._")
        else:
            for idx, msg in enumerate(turns, start=1):
                role = "Pengguna" if msg.get("role") == "user" else "AI Copilot"
                lines.append(f"### {idx}. {role}\n{msg.get('content', '')}\n")

        lines.append("## Telemetri Alat MCP & RAG (Turn Terakhir)")
        if calls:
            for c in calls:
                lines.append(
                    f"- Langkah {c.get('iteration')}: `{c.get('tool_name')}` ({c.get('tool_type')}) "
                    f"→ **{c.get('status')}** ({c.get('latency_ms')} ms) — {c.get('summary')}"
                )
        else:
            lines.append("_Tidak ada panggilan alat pada turn terakhir._")

        lines.append("\n## Grounded Sources (Turn Terakhir)")
        if sources:
            for s in sources:
                lines.append(f"- `{s.get('source', '-')}` | {s.get('section', '-')} (Sim: {float(s.get('similarity', 0.0)):.4f})")
        else:
            lines.append("_Tidak ada chunk SOP terlampir pada turn terakhir._")

        out_path = Path(tempfile.gettempdir()) / f"audit_sesi_allianz_{int(time.time())}.md"
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return str(out_path)
    except Exception:
        return None


async def refresh_health_state() -> tuple[dict[str, Any], str, str]:
    """Menjalankan probe langsung ke ChromaDB, SQLite, dan FastMCP Server serta warm-up RAG."""
    try:
        start_background_rag_warmup()
        health = await probe_system_health()
        mcp_html, _ = _render_mcp_status_html(health, [], exec_state="Idle")
        all_ok = health.get("mcp_ok") and health.get("chroma_ok") and health.get("sqlite_ok")
        banner = _render_status_banner(
            "Siap Membantu" if all_ok else "Perlu Perhatian",
            f"Basis SOP: {health.get('chroma_count', 0)} dokumen · Database: {health.get('sqlite_count', 0)} klaim · "
            f"{len(health.get('mcp_tools', []))} alat siap ({health.get('mcp_latency_ms', 0)} ms)",
            PRIMARY_MODEL,
            0,
            mcp_ok=bool(health.get("mcp_ok", False)),
        )
        return health, mcp_html, banner
    except Exception as exc:
        err_health = {"mcp_ok": False, "chroma_ok": False, "sqlite_ok": False, "error": str(exc)}
        mcp_html, _ = _render_mcp_status_html(err_health, [], exec_state="Error Probe")
        banner = _render_status_banner("Perlu Perhatian", f"Gagal memeriksa koneksi sistem: {exc}", PRIMARY_MODEL, 0, mcp_ok=False)
        return err_health, mcp_html, banner


# ---------------------------------------------------------------------------
# Handler Pipeline Milestone 1, 2, 3 & 4
# ---------------------------------------------------------------------------

def run_m1_ucs_simulation(start_node: str, goal_node: str) -> tuple[str, pd.DataFrame]:
    """Menjalankan algoritma Uniform Cost Search (Milestone 1) untuk simulator web."""
    try:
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
    except Exception as exc:
        return f"⚠️ **Galat Simulator UCS:** `{exc}`", pd.DataFrame()


def run_m2_scheduler(skala: str, metode: str) -> tuple[str, pd.DataFrame]:
    """Menjalankan solver penjadwalan staf verifikator klaim (Milestone 2: CSP AC-3+MRV / GA)."""
    try:
        is_small = "Kecil" in (skala or "")
        problem = generate_allianz_problem_small() if is_small else generate_allianz_problem_large()

        if "CSP" in (metode or ""):
            assignment, stats = CSPSolver(problem).solve(use_ac3=True)
            algo_label = "CSP (AC-3 + Backtracking MRV + LCV)"
        else:
            assignment, stats = GASolver(problem, pop_size=60, generations=50, random_seed=42).solve()
            algo_label = "Genetic Algorithm (Tournament + Elitism)"

        solved = stats.get("solved", False)
        exec_ms = stats.get("execution_time_ms", 0.0)
        extra = (
            f"- **Nodes Expanded:** `{stats.get('nodes_expanded')}` | **Backtracks:** `{stats.get('backtracks_count')}`"
            if "CSP" in (metode or "")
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
    except Exception as exc:
        return f"⚠️ **Galat Solver Penjadwalan:** `{exc}`", pd.DataFrame()


def run_m3_rag_inspector(query: str, top_k: int, threshold: float) -> tuple[str, pd.DataFrame]:
    """Menjalankan pencarian semantik langsung pada ChromaDB (Milestone 3) beserta uji ambang OOD."""
    try:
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
    except Exception as exc:
        return f"⚠️ **Galat Pencarian RAG ChromaDB:** `{exc}`", pd.DataFrame()


def load_claims_table(status_filter: str = "Semua") -> tuple[pd.DataFrame, str, Any]:
    """Memuat tabel klaim operasional dari SQLite beserta HTML KPI dan grafik distribusi."""
    try:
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
            fig.update_layout(
                height=280,
                margin=dict(l=10, r=10, t=40, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#64748b"),
            )
        else:
            fig = px.pie(title="Data Kosong")

        return display_df, kpi_html, fig
    except Exception as exc:
        empty_df = pd.DataFrame(columns=["No. Klaim", "Nasabah", "Jenis", "Nominal Diajukan", "Limit Tahunan", "Status", "Status Polis"])
        err_kpi = f"<div class='panel-card'>⚠️ Gagal memuat database klaim: {html.escape(str(exc))}</div>"
        return empty_df, err_kpi, px.pie(title="Gagal Memuat Data")


def update_claim_status_hitl(no_klaim: str, new_status: str, catatan: str) -> tuple[str, pd.DataFrame, str, Any]:
    """Memperbarui status klaim di SQLite melalui keputusan Human-in-the-Loop."""
    try:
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
    except Exception as exc:
        df, kpi, fig = load_claims_table("Semua")
        return f"⚠️ **Gagal memperbarui SQLite:** `{exc}`", df, kpi, fig


def reset_claims_seed_hitl() -> tuple[str, pd.DataFrame, str, Any]:
    """Mengembalikan 4 data klaim awal ke kondisi seed standar untuk demo."""
    try:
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
    except Exception as exc:
        df, kpi, fig = load_claims_table("Semua")
        return f"⚠️ **Gagal mereset seed SQLite:** `{exc}`", df, kpi, fig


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
        exec_state="Idle",
    )
    initial_src_head, _, initial_src_prev = _render_sources_panel([], False)

    with gr.Blocks(title="Allianz Claim AI Copilot", analytics_enabled=False, fill_width=True) as blocks:
        # State sesi multi-turn & transparansi
        session_state = gr.State([])
        sources_state = gr.State([])
        calls_state = gr.State([])
        ood_state = gr.State(False)
        health_state = gr.State({})

        gr.HTML(
            """
            <div class="allianz-hero">
                <div>
                    <h1>Allianz Claim AI Copilot 🛡️</h1>
                    <p>Asisten Cerdas Verifikasi Klaim Asuransi Kesehatan · Integrasi Alur Verifikasi, Jadwal Tim, SOP &amp; Database Klaim</p>
                </div>
                <div class="hero-badges">
                    <span class="hero-badge">Rute UCS (M1)</span>
                    <span class="hero-badge">Jadwal CSP/GA (M2)</span>
                    <span class="hero-badge">205 SOP RAG (M3)</span>
                    <span class="hero-badge">ReAct + FastMCP (M4)</span>
                </div>
            </div>
            """
        )

        with gr.Tabs():
            # ===============================================================
            # TAB 1: ASISTEN AI KLAIM (RINGKAS, BERSIH & TERORGANISIR)
            # ===============================================================
            with gr.Tab("💬 Asisten AI Klaim"):
                status_banner = gr.HTML(
                    _render_status_banner(
                        "Siap Membantu",
                        "Ketik pertanyaan klaim di kiri, lalu periksa sumber SOP & aktivitas alat AI di panel kanan.",
                        PRIMARY_MODEL,
                        0,
                    )
                )

                with gr.Row(equal_height=False):
                    # Kolom Kiri: Ruang Percakapan Utama + Kontrol Human-Agency
                    with gr.Column(scale=7, min_width=420):
                        chatbot = gr.Chatbot(
                            value=[{"role": "assistant", "content": WELCOME_MESSAGE}],
                            label="Percakapan dengan Asisten Klaim",
                            height=460,
                            resizable=True,
                            layout="bubble",
                            sanitize_html=False,
                            allow_tags=True,
                            buttons=["copy", "copy_all"],
                        )

                        with gr.Row():
                            msg_input = gr.Textbox(
                                placeholder="Ketik pertanyaan Anda (tekan Enter untuk kirim)...",
                                label="Pesan Pengguna",
                                show_label=False,
                                scale=7,
                                lines=1,
                            )
                            send_btn = gr.Button("Kirim 🚀", variant="primary", scale=2)
                            stop_btn = gr.Button("⏹️ Hentikan", variant="stop", scale=1)
                            reset_btn = gr.Button("🔄 Chat Baru", variant="secondary", scale=2)

                        gr.Markdown("##### 💡 Contoh Pertanyaan Cepat *(klik untuk mengisi kotak pesan)*")
                        with gr.Row(elem_classes=["quick-prompts-wrap"]):
                            btn_s1 = gr.Button("1. Cek Klaim & Estimasi 80%", size="sm", variant="secondary")
                            btn_s2 = gr.Button("2. Ubah Tanggungan 90% (Lanjut)", size="sm", variant="secondary")
                            btn_s3 = gr.Button("3. Cek Nomor 0487 (Auto-Format)", size="sm", variant="secondary")
                            btn_s4 = gr.Button("4. Audit Fraud & Jadwal Tim", size="sm", variant="secondary")
                            btn_s5 = gr.Button("5. Tanya Di Luar SOP (STNK)", size="sm", variant="secondary")

                        with gr.Accordion("📖 Lihat Teks Lengkap Contoh Skenario Bisnis (gr.Examples)", open=False):
                            gr.Examples(
                                examples=[
                                    [QUICK_SCENARIOS["s1"]],
                                    [QUICK_SCENARIOS["s2"]],
                                    [QUICK_SCENARIOS["s3"]],
                                    [QUICK_SCENARIOS["s4"]],
                                    [QUICK_SCENARIOS["s5"]],
                                ],
                                inputs=[msg_input],
                                label="Pilih contoh untuk menyalin pertanyaan ke kotak input:",
                            )

                    # Kolom Kanan: Panel Transparansi Rapi Berbasis Sub-Tab
                    with gr.Column(scale=5, min_width=360):
                        with gr.Tabs():
                            with gr.Tab("📚 Sumber SOP"):
                                sources_header_html = gr.HTML(initial_src_head)
                                source_selector = gr.Dropdown(
                                    choices=[],
                                    value=None,
                                    label="Pilih Dokumen Rujukan",
                                    interactive=True,
                                )
                                source_preview_html = gr.HTML(initial_src_prev)

                            with gr.Tab("🔌 Alat MCP & Log"):
                                mcp_status_html = gr.HTML(initial_mcp_html)
                                with gr.Row():
                                    probe_btn = gr.Button("🔄 Cek Ulang Koneksi MCP", size="sm", variant="secondary")
                                    export_btn = gr.DownloadButton("📥 Unduh Log Audit (.md)", size="sm", variant="secondary")
                                gr.Markdown("##### 📊 Riwayat Pemanggilan Alat pada Respons Ini")
                                mcp_calls_df = gr.Dataframe(
                                    value=initial_mcp_df,
                                    interactive=False,
                                    wrap=True,
                                    max_height=220,
                                )

                            with gr.Tab("🧠 Cara AI Berpikir"):
                                gr.HTML(
                                    "<div class='guide-note'>Menampilkan langkah penalaran agen ReAct "
                                    "(<b>Pemikiran → Pemanggilan Alat → Hasil Observasi</b>) secara terpisah dari jawaban akhir.</div>"
                                )
                                with gr.Accordion("🔍 Rincian Langkah Analisis AI (Thought Trace)", open=True):
                                    trace_markdown = gr.Markdown(
                                        "*Belum ada langkah analisis pada sesi ini. Kirim pertanyaan untuk melihat alur **Pemikiran → Aksi Alat → Hasil** secara bertahap.*"
                                    )

                            with gr.Tab("⚙️ Pengaturan"):
                                gr.HTML(
                                    "<div class='guide-note'>Kontrol <b>Human-Agency</b> untuk mengatur model, ketelitian pencarian SOP, dan kunci API sesi.</div>"
                                )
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
                                    label="Ketelitian Kecocokan SOP (Ambang OOD)",
                                )
                                max_iter_slider = gr.Slider(
                                    minimum=3,
                                    maximum=15,
                                    step=1,
                                    value=10,
                                    label="Batas Maksimum Langkah Analisis",
                                )
                                embed_details_chk = gr.Checkbox(
                                    value=True,
                                    label="Sertakan lipatan ringkasan langkah analisis (<details>) di dalam gelembung chat",
                                )
                                api_key_box = gr.Textbox(
                                    value="",
                                    type="password",
                                    label="GEMINI_API_KEY Sesi (Opsional)",
                                    placeholder="Kosongkan jika sudah diatur di terminal / environment",
                                )
                                theme_toggle_btn = gr.Button("🌓 Ganti Mode Gelap / Terang", size="sm", variant="secondary")

            # ===============================================================
            # TAB 2: MILESTONE 1 — OPTIMASI RUTE UCS
            # ===============================================================
            with gr.Tab("🗺️ Simulasi Alur Verifikasi (M1)"):
                gr.Markdown(
                    "### Simulator Jalur Verifikasi Klaim Tercepat — Uniform Cost Search\n"
                    "Pilih tahap awal dan tujuan untuk melihat jalur pemeriksaan dengan total waktu paling singkat."
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        ucs_nodes = list(GRAPH_ALLIANZ.keys())
                        m1_start = gr.Dropdown(choices=ucs_nodes, value="Pengajuan", label="Tahap Awal")
                        m1_goal = gr.Dropdown(choices=ucs_nodes, value="Pencairan", label="Tahap Tujuan")
                        m1_run_btn = gr.Button("Hitung Rute Optimal UCS 🚀", variant="primary")
                        m1_result_md = gr.Markdown("*Klik tombol di atas untuk menghitung rute tercepat.*")
                        m1_steps_df = gr.Dataframe(interactive=False, label="Rincian Transisi Tahap Optimal")
                    with gr.Column(scale=5):
                        if GRAPH_IMAGE_PATH.exists():
                            gr.Image(
                                value=str(GRAPH_IMAGE_PATH),
                                label="Peta Alur Verifikasi Klaim Allianz (graph_alianz.png)",
                                interactive=False,
                            )
                        else:
                            gr.Markdown("*Berkas `graph_alianz.png` tidak ditemukan di direktori utama.*")

            # ===============================================================
            # TAB 3: MILESTONE 2 — PENJADWALAN VERIFIKATOR (CSP AC-3+MRV & GA)
            # ===============================================================
            with gr.Tab("👥 Penjadwalan Tim Evaluator (M2)"):
                gr.Markdown(
                    "### Optimasi Jadwal Tugas Staf Verifikator Klaim (CSP & Genetic Algorithm)\n"
                    "Menyusun jadwal shift otomatis dengan mematuhi sertifikasi staf, aturan istirahat malam-ke-pagi, dan batas beban kerja mingguan."
                )
                with gr.Row():
                    m2_scale = gr.Radio(
                        choices=[
                            "Skala Kecil (3 Hari, 24 Slot, 8 Staf)",
                            "Skala Besar (7 Hari, 84 Slot, 24 Staf)",
                        ],
                        value="Skala Kecil (3 Hari, 24 Slot, 8 Staf)",
                        label="Pilih Skala Penjadwalan",
                    )
                    m2_method = gr.Radio(
                        choices=[
                            "CSP (AC-3 + Backtracking MRV)",
                            "Genetic Algorithm (Elitism)",
                        ],
                        value="CSP (AC-3 + Backtracking MRV)",
                        label="Pilih Metode Optimasi",
                    )
                m2_run_btn = gr.Button("Buat Jadwal Evaluator 📅", variant="primary")
                m2_summary_md = gr.Markdown("*Klik tombol di atas untuk menghasilkan jadwal tugas evaluator.*")
                m2_schedule_df = gr.Dataframe(interactive=False, wrap=True, max_height=380, label="Tabel Jadwal Penugasan Evaluator")

            # ===============================================================
            # TAB 4: MILESTONE 3 & 4 — DATA KLAIM & BASIS SOP
            # ===============================================================
            with gr.Tab("📂 Data Klaim & Basis SOP (M3–M4)"):
                m4_kpi_html = gr.HTML(initial_kpi_html)
                with gr.Row():
                    with gr.Column(scale=6):
                        gr.Markdown("### 📋 Daftar Klaim Operasional (`data/klaim.db`)")
                        status_opts = ["Semua"] + sorted(initial_claims_df["Status"].unique().tolist()) if not initial_claims_df.empty else ["Semua"]
                        m4_filter = gr.Dropdown(choices=status_opts, value="Semua", label="Filter Status Klaim")
                        m4_claims_df = gr.Dataframe(value=initial_claims_df, interactive=False, wrap=True, max_height=260)

                        gr.Markdown("#### ✋ Persetujuan / Pembaruan Status oleh Petugas (Human-in-the-Loop)")
                        with gr.Row():
                            hitl_claim_id = gr.Dropdown(choices=claim_ids, value=claim_ids[0], label="No. Klaim", allow_custom_value=True)
                            hitl_new_status = gr.Dropdown(
                                choices=["Dalam Proses", "Audit Fraud", "Disetujui - Siap Pencairan", "Selesai", "Ditolak"],
                                value="Disetujui - Siap Pencairan",
                                label="Status Baru",
                            )
                        hitl_note = gr.Textbox(label="Catatan Verifikator (Opsional)", placeholder="Misal: Dokumen RS & polis tervalidasi")
                        with gr.Row():
                            hitl_save_btn = gr.Button("Simpan Status Klaim ✅", variant="primary")
                            hitl_reset_btn = gr.Button("Pulihkan 4 Data Awal 🔄", variant="secondary")
                        hitl_feedback_md = gr.Markdown("")

                    with gr.Column(scale=6):
                        m4_plot = gr.Plot(value=initial_fig, label="Distribusi Status Klaim")
                        gr.Markdown("### 🔍 Pencarian Langsung Basis Pengetahuan SOP (ChromaDB)")
                        m3_query = gr.Textbox(
                            value="syarat pengajuan klaim rawat inap dan batas waktu",
                            label="Kata Kunci / Pertanyaan SOP",
                        )
                        with gr.Row():
                            m3_topk = gr.Slider(1, 6, value=3, step=1, label="Jumlah Dokumen")
                            m3_thresh = gr.Slider(0.30, 0.75, value=OOD_THRESHOLD, step=0.05, label="Ambang Relevansi")
                        m3_search_btn = gr.Button("Cari di 205 Chunk SOP 🔎", variant="primary")
                        m3_summary_md = gr.Markdown("")
                        m3_results_df = gr.Dataframe(interactive=False, wrap=True, max_height=240)

                        with gr.Accordion(f"📁 Daftar Berkas SOP ({len(sop_catalog_df)} File di data/corpus)", open=False):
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
        stop_btn.click(
            fn=handle_stop_generation,
            inputs=[chatbot, health_state, calls_state, session_state, model_dropdown],
            outputs=[chatbot, status_banner, mcp_status_html, mcp_calls_df],
            cancels=[send_event, enter_event],
        )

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

        theme_toggle_btn.click(fn=None, inputs=None, outputs=None, js=TOGGLE_THEME_JS)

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
    """Meluncurkan server web Gradio secara lokal dengan antrean non-blocking."""
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.queue(default_concurrency_limit=8, max_size=32).launch(
        server_name=server_name,
        server_port=server_port,
        theme=APP_THEME,
        css=APP_CSS,
        show_error=True,
    )


if __name__ == "__main__":
    main()
