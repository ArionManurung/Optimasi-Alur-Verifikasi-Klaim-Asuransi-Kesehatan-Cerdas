import asyncio
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from agent_core import run_react_agent
from mcp_server import DB_PATH, _get_db_connection

# 1. KONFIGURASI HALAMAN
st.set_page_config(
    page_title="Allianz Claim AI Copilot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CUSTOM CSS (TEMA KORPORAT ALLIANZ)
st.markdown("""
<style>
    .stApp {
        background-color: #f4f7fc;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    /* Header Banner */
    .allianz-header {
        background: linear-gradient(135deg, #003781 0%, #0055b8 100%);
        color: white;
        padding: 22px 26px;
        border-radius: 14px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 55, 129, 0.15);
    }
    .allianz-header h2 {
        margin: 0;
        font-weight: 700;
        color: white;
        font-size: 1.6rem;
    }
    .allianz-header p {
        margin: 6px 0 0 0;
        color: #dbeafe;
        font-size: 0.95rem;
    }
    /* KPI Cards */
    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 18px;
        border-top: 4px solid #003781;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .kpi-title { color: #64748b; font-size: 0.85rem; font-weight: 600; margin-bottom: 6px; }
    .kpi-value { color: #003781; font-size: 1.7rem; font-weight: 700; }
    .kpi-sub { font-size: 0.78rem; margin-top: 4px; font-weight: 600; color: #10b981; }

    /* Panel Kanan */
    .copilot-header {
        background: #003781;
        color: white;
        padding: 14px 18px;
        border-radius: 12px 12px 0 0;
        margin-bottom: 0px;
    }
    .copilot-header h4 { margin: 0; color: white; font-size: 1.05rem; }
    .copilot-header p { margin: 2px 0 0 0; color: #bfdbfe; font-size: 0.8rem; }

    .right-card {
        background: white;
        border-radius: 12px;
        padding: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
        margin-top: 14px;
    }
    .quote-card {
        background: linear-gradient(135deg, #003781 0%, #007ab3 100%);
        border-radius: 12px;
        padding: 18px;
        color: white;
        text-align: center;
        font-style: italic;
        font-weight: 500;
        margin-top: 14px;
    }
    div[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# 3. SIDEBAR NAVIGATION
with st.sidebar:
    st.markdown("<h2 style='color:#003781; font-weight:800; margin-bottom:0;'>Allianz 🛡️</h2><span style='font-size:0.85rem; color:#64748b;'>Health Claim AI System</span>", unsafe_allow_html=True)
    st.markdown("---")
    menu = st.radio(
        "Navigasi Utama",
        ["📊 Dashboard", "📋 Data Klaim", "🤖 AI Copilot"],
        index=0
    )
    st.markdown("---")
    st.info("**Arsitektur Aktif (M4):**\n- **LLM:** Gemini 2.5 Flash\n- **RAG:** ChromaDB (12 SOP)\n- **Tools:** FastMCP Server\n- **Routing:** UCS Algorithm")

def _load_claims_df() -> pd.DataFrame:
    """Membaca data klaim operasional langsung dari database SQLite (data/klaim.db)."""
    with _get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT no_klaim AS "No. Klaim",
                   nasabah AS "Nasabah",
                   jenis AS "Jenis",
                   klaim_diajukan AS "Nominal",
                   limit_tahunan AS "Limit Tahunan",
                   status AS "Status",
                   CASE WHEN polis_aktif = 1 THEN 'Aktif' ELSE 'Tidak Aktif' END AS "Status Polis"
            FROM klaim
            ORDER BY no_klaim DESC
            """
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["Nominal"] = df["Nominal"].apply(lambda x: f"Rp {x:,.0f}".replace(",", "."))
        df["Limit Tahunan"] = df["Limit Tahunan"].apply(lambda x: f"Rp {x:,.0f}".replace(",", "."))
    return df


def _render_copilot_panel(chat_height: int = 360) -> None:
    """Merender panel chat Allianz AI Copilot beserta jejak penalaran ReAct."""
    st.markdown("""
    <div class="copilot-header">
        <h4>🤖 Allianz AI Copilot</h4>
        <p>Didukung Gemini Flash, ChromaDB SOP & FastMCP (SQLite)</p>
    </div>
    """, unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "Halo! Saya **Allianz AI Copilot**. Anda bisa menanyakan prosedur SOP klaim, "
                    "cek status klaim (misal `CL-2026-0487`), hitung estimasi pencairan, atau rute verifikasi UCS."
                ),
                "trace": [],
            }
        ]

    chat_container = st.container(height=chat_height, border=True)
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("trace"):
                    with st.expander("🔍 Lihat Jejak Penalaran (ReAct Trace)"):
                        for step in msg["trace"]:
                            st.code(step, language="text")

    with st.form("copilot_form", clear_on_submit=True):
        user_prompt = st.text_input("Tanya AI Copilot...", placeholder="Contoh: Cek status CL-2026-0487 & rute UCS...")
        submit_btn = st.form_submit_button("Kirim 🚀", use_container_width=True)

    if submit_btn and user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt, "trace": []})
        with st.spinner("Agen sedang menalar (Thought -> Action -> Observation)..."):
            try:
                hasil = asyncio.run(run_react_agent(user_prompt))
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": hasil["final_answer"],
                    "trace": hasil["trace"],
                })
            except Exception as exc:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"⚠️ Terjadi kendala saat memproses permintaan: `{exc}`",
                    "trace": [],
                })
        st.rerun()


# 4. LAYOUT UTAMA BERDASARKAN MENU SIDEBAR
if menu == "🤖 AI Copilot":
    st.markdown("""
    <div class="allianz-header">
        <h2>Allianz Claim AI Copilot 🤖</h2>
        <p>Mode fokus orkestrasi agen ReAct: LLM + RAG ChromaDB + FastMCP Tools.</p>
    </div>
    """, unsafe_allow_html=True)
    _render_copilot_panel(chat_height=460)
elif menu == "📋 Data Klaim":
    col_main, col_right = st.columns([2.3, 1.2], gap="large")
    with col_main:
        st.markdown("""
        <div class="allianz-header">
            <h2>Data Pengajuan Klaim & Korpus SOP 📋</h2>
            <p>Data operasional langsung dari SQLite (<code>data/klaim.db</code>) dan daftar SOP Milestone 3.</p>
        </div>
        """, unsafe_allow_html=True)
        df_claims = _load_claims_df()
        status_opts = ["Semua"] + sorted(df_claims["Status"].unique().tolist()) if not df_claims.empty else ["Semua"]
        selected_status = st.selectbox("Filter Status Klaim", status_opts)
        if selected_status != "Semua":
            df_claims = df_claims[df_claims["Status"] == selected_status]
        st.dataframe(df_claims, use_container_width=True, hide_index=True)

        corpus_dir = Path("data/corpus")
        if corpus_dir.exists():
            sop_files = sorted(p.name for p in corpus_dir.glob("*.txt"))
            st.markdown(f"##### 📚 Korpus SOP Internal ({len(sop_files)} Dokumen)")
            st.dataframe(pd.DataFrame({"Nama Dokumen SOP": sop_files}), use_container_width=True, hide_index=True, height=240)
    with col_right:
        _render_copilot_panel(chat_height=380)
else:
    col_main, col_right = st.columns([2.3, 1.2], gap="large")

    with col_main:
        st.markdown("""
        <div class="allianz-header">
            <h2>Allianz Claim AI Copilot 🛡️</h2>
            <p>Selamat datang di Sistem Orkestrasi Cerdas Verifikasi Klaim Asuransi Kesehatan.</p>
        </div>
        """, unsafe_allow_html=True)

        # KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown("<div class='kpi-card'><div class='kpi-title'>Total Klaim Hari Ini</div><div class='kpi-value'>48</div><div class='kpi-sub'>↑ 12% vs kemarin</div></div>", unsafe_allow_html=True)
        with k2:
            st.markdown("<div class='kpi-card'><div class='kpi-title'>Rata-rata Proses</div><div class='kpi-value'>30 mnt</div><div class='kpi-sub'>⚡ Optimal via UCS</div></div>", unsafe_allow_html=True)
        with k3:
            st.markdown("<div class='kpi-card'><div class='kpi-title'>Akurasi Grounding</div><div class='kpi-value'>100%</div><div class='kpi-sub'>✓ Tervalidasi SOP</div></div>", unsafe_allow_html=True)
        with k4:
            st.markdown("<div class='kpi-card'><div class='kpi-title'>Nasabah Aktif</div><div class='kpi-value'>1.248</div><div class='kpi-sub'>↑ 8% bulan ini</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Charts Row
        c_chart1, c_chart2 = st.columns([1.5, 1])
        with c_chart1:
            st.markdown("##### 📈 Tren Klaim 7 Hari Terakhir")
            dates = ['04 Des', '05 Des', '06 Des', '07 Des', '08 Des', '09 Des', '10 Des']
            df_trend = pd.DataFrame({'Tanggal': dates, 'Diterima': [38, 28, 42, 50, 35, 48, 54], 'Selesai': [22, 18, 26, 38, 28, 36, 42]})
            fig_line = px.line(df_trend, x='Tanggal', y=['Diterima', 'Selesai'], color_discrete_sequence=['#003781', '#007ab3'], markers=True)
            fig_line.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), legend_title_text='', paper_bgcolor='white', plot_bgcolor='white')
            st.plotly_chart(fig_line, use_container_width=True)

        with c_chart2:
            st.markdown("##### 🍩 Kategori Klaim")
            df_pie = pd.DataFrame({'Kategori': ['Rawat Inap', 'Rawat Jalan', 'Bedah', 'Lainnya'], 'Jumlah': [42, 28, 18, 12]})
            fig_pie = px.pie(df_pie, values='Jumlah', names='Kategori', hole=0.6, color_discrete_sequence=['#003781', '#0055b8', '#007ab3', '#93c5fd'])
            fig_pie.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor='white')
            st.plotly_chart(fig_pie, use_container_width=True)

        # Tabel Klaim langsung dari SQLite
        st.markdown("##### 📋 Daftar Pengajuan Klaim Terbaru")
        st.dataframe(_load_claims_df(), use_container_width=True, hide_index=True)

    # 5. PANEL KANAN: AI COPILOT (REACT + RAG + MCP)
    with col_right:
        _render_copilot_panel(chat_height=360)

        st.markdown("""
        <div class="quote-card">
            "Lebih cepat, lebih mudah, lebih pasti."<br>
            <span style="font-size:0.85rem; font-weight:700;">Allianz Indonesia 🛡️</span>
        </div>
        """, unsafe_allow_html=True)