"""Unit & integration tests untuk Milestone 5: Gradio Web App, Streaming, Multi-Turn, Grounded Sources & MCP Status."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import agent_core
import app as gradio_app
from mcp_server import alokasi_jadwal_verifikator


def test_structured_rag_and_ood():
    res = agent_core.cari_sop_terstruktur("prosedur pengajuan klaim rawat inap", n_results=3)
    assert res["is_ood"] is False
    assert res["top_similarity"] >= agent_core.OOD_THRESHOLD
    assert len(res["chunks"]) >= 1
    first = res["chunks"][0]
    assert {"chunk_id", "source", "section", "similarity", "text"}.issubset(first.keys())

    ood = agent_core.cari_sop_terstruktur("cara perpanjang STNK kendaraan bermotor", n_results=3)
    assert ood["is_ood"] is True
    assert ood["chunks"] == []
    assert ood["text"].startswith("TIDAK_DITEMUKAN")


def test_mcp_m2_scheduler_and_four_tools_stdio():
    csp_res = alokasi_jadwal_verifikator(skala="kecil", metode="csp")
    assert csp_res["status"] == "success"
    assert csp_res["total_variabel"] == 24
    assert len(csp_res["contoh_penugasan"]) > 0

    ga_res = alokasi_jadwal_verifikator(skala="kecil", metode="ga")
    assert ga_res["metode"] == "GA"
    assert ga_res["total_variabel"] == 24

    async def _check_tools():
        server_path = ROOT_DIR / "mcp_server.py"
        params = StdioServerParameters(command=sys.executable, args=[str(server_path)])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_res = await session.list_tools()
                names = {t.name for t in tools_res.tools}
                assert {
                    "cek_status_klaim",
                    "hitung_estimasi_manfaat",
                    "hitung_rute_ucs",
                    "alokasi_jadwal_verifikator",
                }.issubset(names)

    asyncio.run(_check_tools())


def test_multi_turn_history_formatter_strips_details():
    history = [
        {"role": "user", "content": "Cek klaim CL-2026-0487"},
        {
            "role": "assistant",
            "content": "<details><summary>Trace</summary><pre>Thought: cek</pre></details>\n\nKlaim CL-2026-0487 berstatus Dalam Proses.",
        },
    ]
    formatted = agent_core._format_conversation_history(history)
    assert "RIWAYAT PERCAKAPAN SEBELUMNYA:" in formatted
    assert "Cek klaim CL-2026-0487" in formatted
    assert "Klaim CL-2026-0487 berstatus Dalam Proses." in formatted
    assert "<details>" not in formatted


def test_stream_react_agent_mocked_multi_turn_and_transparency():
    captured_prompts: list[str] = []

    class _FakeModels:
        def __init__(self) -> None:
            self.call_idx = 0

        def generate_content_stream(self, *, model, contents, config):
            captured_prompts.append(contents)
            self.call_idx += 1
            if self.call_idx == 1:
                yield SimpleNamespace(
                    text='Thought: Saya akan mengecek status klaim di MCP.\nAction: cek_status_klaim | {"no_klaim": "CL-2026-0487"}'
                )
            elif self.call_idx == 2:
                yield SimpleNamespace(
                    text='Thought: Saya cek aturan SOP di ChromaDB.\nAction: cari_sop_internal | {"query": "syarat pengajuan klaim"}'
                )
            else:
                yield SimpleNamespace(text="Final Answer: Klaim **CL-2026-0487** ")
                yield SimpleNamespace(text="atas nama **Siti Nurhaliza** berstatus Dalam Proses ")
                yield SimpleNamespace(text="[Sumber: SOP_01_Pengajuan_Klaim.txt | Bagian: 1].")

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            self.models = _FakeModels()

    async def _run():
        events = []
        prior = [
            {"role": "user", "content": "Halo"},
            {"role": "assistant", "content": "Halo, ada yang bisa dibantu terkait klaim Allianz?"},
        ]
        with patch.object(agent_core.genai, "Client", _FakeClient):
            async for ev in agent_core.stream_react_agent(
                user_query="Cek klaim CL-2026-0487 dan syaratnya",
                chat_history=prior,
                api_key="dummy-test-key",
            ):
                events.append(ev)
        return events

    events = asyncio.run(_run())
    stages = [e["stage"] for e in events]
    assert "init" in stages
    assert "tool_start" in stages
    assert "tool_result" in stages
    assert stages.count("answer_token") >= 2
    assert stages[-1] == "done"

    final_ev = events[-1]
    assert "Siti Nurhaliza" in final_ev["partial_answer"]
    assert len(final_ev["sources"]) >= 1
    assert len(final_ev["mcp_calls"]) == 2
    assert final_ev["mcp_calls"][0]["tool_name"] == "cek_status_klaim"
    assert final_ev["mcp_calls"][0]["status"] == "success"
    assert final_ev["mcp_calls"][1]["tool_name"] == "cari_sop_internal"
    assert "Halo, ada yang bisa dibantu" in captured_prompts[0]


def test_probe_system_health():
    health = asyncio.run(agent_core.probe_system_health())
    assert health["chroma_ok"] is True
    assert health["chroma_count"] == 205
    assert health["sqlite_ok"] is True
    assert health["sqlite_count"] >= 4
    assert health["mcp_ok"] is True
    assert "cek_status_klaim" in health["mcp_tools"]
    assert "alokasi_jadwal_verifikator" in health["mcp_tools"]


def test_gradio_handlers_and_pipeline_tabs():
    # Milestone 1 UCS
    md_m1, df_m1 = gradio_app.run_m1_ucs_simulation("Pengajuan", "Pencairan")
    assert "30 menit" in md_m1
    assert len(df_m1) == 4

    # Milestone 2 CSP
    md_m2, df_m2 = gradio_app.run_m2_scheduler("Skala Kecil (3 Hari, 24 Slot, 8 Staf)", "CSP (AC-3 + Backtracking MRV)")
    assert "Solusi Jadwal Sah Ditemukan" in md_m2
    assert len(df_m2) == 24

    # Milestone 3 RAG Inspector
    md_m3_in, df_m3_in = gradio_app.run_m3_rag_inspector("syarat pengajuan klaim", 3, 0.50)
    assert "IN-DOMAIN" in md_m3_in
    assert len(df_m3_in) >= 1

    md_m3_ood, df_m3_ood = gradio_app.run_m3_rag_inspector("perpanjang STNK motor hilang", 3, 0.50)
    assert "OUT-OF-DOMAIN" in md_m3_ood
    assert df_m3_ood.empty

    # Milestone 4 SQLite Claims & Export
    df_claims, kpi_html, _ = gradio_app.load_claims_table("Semua")
    assert len(df_claims) >= 4
    assert "Total Klaim SQLite" in kpi_html

    export_path = gradio_app.export_audit_transcript(
        [{"role": "user", "content": "Cek klaim"}, {"role": "assistant", "content": "OK"}],
        [{"source": "SOP_01.txt", "section": "1", "similarity": 0.72}],
        [{"iteration": 1, "tool_name": "cek_status_klaim", "tool_type": "MCP Tool", "status": "success", "latency_ms": 12.0, "summary": "ok"}],
    )
    assert export_path is not None and Path(export_path).exists()
    Path(export_path).unlink(missing_ok=True)


def test_handle_chat_stream_missing_key_graceful():
    async def _run():
        outputs = []
        old_key = os.environ.pop("GEMINI_API_KEY", None)
        try:
            async for item in gradio_app.handle_chat_stream(
                user_message="Cek status CL-2026-0487",
                chatbot_messages=[],
                session_turns=[],
                health_state={},
                model_choice="Auto (gemini-2.5-flash + fallback)",
                ood_threshold=0.50,
                max_iterations=5,
                embed_details_in_chat=True,
                api_key_override="",
            ):
                outputs.append(item)
        finally:
            if old_key is not None:
                os.environ["GEMINI_API_KEY"] = old_key
        return outputs

    outs = asyncio.run(_run())
    assert len(outs) >= 2
    last_chat = outs[-1][1]
    assert "GEMINI_API_KEY" in last_chat[-1]["content"]


if __name__ == "__main__":
    for fn in (
        test_structured_rag_and_ood,
        test_mcp_m2_scheduler_and_four_tools_stdio,
        test_multi_turn_history_formatter_strips_details,
        test_stream_react_agent_mocked_multi_turn_and_transparency,
        test_probe_system_health,
        test_gradio_handlers_and_pipeline_tabs,
        test_handle_chat_stream_missing_key_graceful,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
