import streamlit as st
import pandas as pd
import plotly.express as px
import asyncio
from agent_core import run_react_agent

# 1. KONFIGURASI HALAMAN
st.set_page_config(
    page_title="Allianz Claim AI | Enterprise Copilot",
    page_icon="https://www.allianz.co.id/favicon.ico",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CUSTOM CSS (ALLIANZ ENTERPRISE MODERN UI)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #f8fafc;
    }

    /* Hide Streamlit default branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Header Banner */
    .allianz-hero {
        background: linear-gradient(120deg, #003781 0%, #004e9e 60%, #007ab3 100%);
        color: white;
        padding: 28px 32px;
        border-radius: 16px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 55, 129, 0.25);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        display: inline-block;
        margin-bottom: 10px;
    }
    .allianz-hero h1 {
        margin: 0;
        font-weight: 700;
        color: white;
        font-size: 1.75rem;
        letter-spacing: -0.5px;
    }
    .allianz-hero p {
        margin: 6px 0 0 0;
        color: #e0f2fe;
        font-size: 0.92rem;
        font-weight: 400;
    }

    /* KPI Cards */
    .kpi-card {
        background: white;
        border-radius: 14px;
        padding: 20px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px -4px rgba(0, 55, 129, 0.08);
    }
    .kpi-label {
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
    }
    .kpi-val {
        color: #0f172a;
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        line-height: 1.1;
    }
    .kpi-trend {
        font-size: 0.78rem;
        margin-top: 8px;
        font-weight: 600;
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
    }
    .trend-up { background: #ecfdf5; color: #059669; }
    .trend-blue { background: #eff6ff; color: #003781; }

    /* Section Titles */
    .section-title {
        color: #0f172a;
        font-size: 1.05rem;
        font-weight: 700;
        margin: 10px 0 12px 0;
        letter-spacing: -0.2px;
    }

    /* Copilot Panel */
    .copilot-top {
        background: #003781;
        color: white;
        padding: 16px 20px;
        border-radius: 14px 14px 0 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .copilot-dot {
        width: 10px;
        height: 10px;
        background-color: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 8px #10b981;
    }
    .copilot-title { font-weight: 700; font-size: 1rem; margin: 0; color: white; }
    .copilot-sub { font-size: 0.78rem; color: #bfdbfe; margin: 0; }

    /* Sidebar */
    div[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    .sidebar-brand {
        padding: 10px 0 16px 0;
        border-bottom: 1px solid #f1f5f9;
        margin-bottom: 16px;
    }
    .brand-logo {
        color: #003781;
        font-size: 1.5rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .brand-tag {
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .tech-pill {
        background: #f1f5f9;
        color: #334155;
        padding: 6px 10px;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 500;
        margin-bottom: 6px;
        border-left: 3px solid #003781;
    }
</style>
""", unsafe_allow_html=True)

# 3. SIDEBAR NAVIGATION
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand-logo">Allianz Care</div>
        <div class="brand-tag">Health Claim Verification System</div>
    </div>
    """, unsafe_allow_html=True)

    menu = st.radio(
        "MENU UTAMA",
        ["Dashboard Ringkasan", "Data Pengajuan Klaim", "Konfigurasi Agen"],
        index=0
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.75rem; font-weight:700; color:#94a3b8; margin-bottom:8px;'>ARSITEKTUR SISTEM (M4)</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="tech-pill"><strong>LLM:</strong> Gemini 2.5 Flash</div>
    <div class="tech-pill"><strong>RAG:</strong> ChromaDB (SOP Korpus)</div>
    <div class="tech-pill"><strong>Tools:</strong> FastMCP Server</div>
    <div class="tech-pill"><strong>Routing:</strong> UCS Algorithm</div>
    """, unsafe_allow_html=True)

# 4. LAYOUT UTAMA & PANEL KANAN
col_main, col_right = st.columns([2.2, 1.25], gap="large")

with col_main:
    # Hero Banner
    st.markdown("""
    <div class="allianz-hero">
        <div>
            <div class="hero-badge">Enterprise AI Orchestration</div>
            <h1>Allianz Claim AI Copilot</h1>
            <p>Sistem verifikasi klaim kesehatan terintegrasi dengan ReAct Agent, RAG SOP, dan FastMCP.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown("<div class='kpi-card'><div class='kpi-label'>Klaim Hari Ini</div><div class='kpi-val'>48</div><span class='kpi-trend trend-up'>+12.4% vs kemarin</span></div>", unsafe_allow_html=True)
    with k2:
        st.markdown("<div class='kpi-card'><div class='kpi-label'>Waktu Proses</div><div class='kpi-val'>30 mnt</div><span class='kpi-trend trend-blue'>Optimal via UCS</span></div>", unsafe_allow_html=True)
    with k3:
        st.markdown("<div class='kpi-card'><div class='kpi-label'>Grounding SOP</div><div class='kpi-val'>100%</div><span class='kpi-trend trend-up'>Terverifikasi</span></div>", unsafe_allow_html=True)
    with k4:
        st.markdown("<div class='kpi-card'><div class='kpi-label'>Nasabah Aktif</div><div class='kpi-val'>1,248</div><span class='kpi-trend trend-blue'>+8% bulan ini</span></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row
    c_chart1, c_chart2 = st.columns([1.45, 1])
    with c_chart1:
        st.markdown("<div class='section-title'>Tren Pemrosesan Klaim (7 Hari)</div>", unsafe_allow_html=True)
        dates = ['04 Des', '05 Des', '06 Des', '07 Des', '08 Des', '09 Des', '10 Des']
        df_trend = pd.DataFrame({
            'Tanggal': dates,
            'Diterima': [38, 28, 42, 50, 35, 48, 54],
            'Selesai': [22, 18, 26, 38, 28, 36, 42]
        })
        fig_line = px.area(
            df_trend, x='Tanggal', y=['Diterima', 'Selesai'],
            color_discrete_sequence=['#003781', '#007ab3'],
            markers=True
        )
        fig_line.update_layout(
            height=240,
            margin=dict(l=0, r=0, t=10, b=0),
            legend_title_text='',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='white',
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor='#f1f5f9')
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with c_chart2:
        st.markdown("<div class='section-title'>Distribusi Kategori</div>", unsafe_allow_html=True)
        df_pie = pd.DataFrame({
            'Kategori': ['Rawat Inap', 'Rawat Jalan', 'Bedah', 'Lainnya'],
            'Jumlah': [42, 28, 18, 12]
        })
        fig_pie = px.pie(
            df_pie, values='Jumlah', names='Kategori', hole=0.65,
            color_discrete_sequence=['#003781', '#0055b8', '#007ab3', '#93c5fd']
        )
        fig_pie.update_layout(
            height=240,
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
            paper_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Tabel Klaim
    st.markdown("<div class='section-title'>Antrean Pengajuan Klaim Terbaru</div>", unsafe_allow_html=True)
    data_klaim = {
        "No. Klaim": ["CL-2026-0487", "CL-2026-0472", "CL-2026-0485", "CL-2026-0484"],
        "Nama Nasabah": ["Siti Nurhaliza", "Budi Santoso", "Maria Febriani", "Rizky Hidayat"],
        "Layanan": ["Rawat Inap", "Rawat Jalan", "Tindakan Bedah", "Rawat Jalan"],
        "Nominal Klaim": ["Rp 12.500.000", "Rp 8.000.000", "Rp 24.000.000", "Rp 4.500.000"],
        "Status": ["Dalam Proses", "Siap Pencairan", "Audit Fraud", "Selesai"]
    }
    st.dataframe(pd.DataFrame(data_klaim), use_container_width=True, hide_index=True)

# 5. PANEL KANAN: AI COPILOT (REACT + RAG + MCP)
with col_right:
    st.markdown("""
    <div class="copilot-top">
        <div class="copilot-dot"></div>
        <div>
            <div class="copilot-title">Allianz AI Copilot</div>
            <div class="copilot-sub">ReAct Agent • Gemini 2.5 Flash • FastMCP</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": "Selamat datang. Saya **Allianz AI Copilot**. Anda dapat menanyakan prosedur SOP klaim, memeriksa status klaim (misal `CL-2026-0487`), menghitung estimasi pencairan, atau mencari rute verifikasi UCS.",
                "trace": []
            }
        ]

    chat_container = st.container(height=410, border=True)
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("trace"):
                    with st.expander("Lihat Jejak Penalaran (ReAct Trace)"):
                        for step in msg["trace"]:
                            st.code(step, language="text")

    with st.form("copilot_form", clear_on_submit=True):
        user_prompt = st.text_input(
            "Instruksi",
            placeholder="Ketik pertanyaan atau nomor klaim...",
            label_visibility="collapsed"
        )
        submit_btn = st.form_submit_button("Kirim Instruksi", use_container_width=True, type="primary")

    if submit_btn and user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt, "trace": []})
        with st.spinner("Agen sedang menalar (Thought -> Action -> Observation)..."):
            hasil = asyncio.run(run_react_agent(user_prompt))
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": hasil["final_answer"],
                "trace": hasil["trace"]
            })
        st.rerun()