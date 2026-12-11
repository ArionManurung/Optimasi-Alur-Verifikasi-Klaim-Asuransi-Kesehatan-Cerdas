"""Unit test untuk komponen Milestone 4: Seed ChromaDB, FastMCP/SQLite, dan parser ReAct."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import agent_core
from mcp_server import cek_status_klaim, hitung_estimasi_manfaat, hitung_rute_ucs
from seed_chroma import COLLECTION_NAME, seed_chroma


def test_seed_chroma_cosine_and_count():
    count = seed_chroma(recompute=False)
    assert count == 205
    col = agent_core._get_chroma_collection()
    assert col.name == COLLECTION_NAME
    assert col.count() == 205
    assert (col.metadata or {}).get("hnsw:space") == "cosine"


def test_rag_in_domain_citation_and_ood_rejection():
    in_domain = agent_core.cari_sop_internal("syarat pengajuan klaim")
    assert "[Sumber:" in in_domain
    assert "Bagian:" in in_domain

    out_of_domain = agent_core.cari_sop_internal("perpanjangan STNK kendaraan hilang dan pajak motor")
    assert out_of_domain.startswith("TIDAK_DITEMUKAN")

    empty_query = agent_core.cari_sop_internal("   ")
    assert empty_query.startswith("Error:")


def test_mcp_tools_validation_and_sqlite_logic():
    ok = cek_status_klaim("CL-2026-0487")
    assert ok["status"] == "success"
    assert ok["data"]["nasabah"] == "Siti Nurhaliza"

    bad_id = cek_status_klaim("0487")
    assert bad_id["status"] == "error"

    not_found = cek_status_klaim("CL-2026-9999")
    assert not_found["status"] == "not_found"

    benefit = hitung_estimasi_manfaat("CL-2026-0487", 0.8)
    assert benefit["status"] == "success"
    assert benefit["estimasi_pencairan"] == 10_000_000

    bad_pct = hitung_estimasi_manfaat("CL-2026-0487", 80.0)
    assert bad_pct["status"] == "error"

    bad_benefit_id = hitung_estimasi_manfaat("0487", 0.8)
    assert bad_benefit_id["status"] == "error"

    ucs = hitung_rute_ucs("Pengajuan", "Pencairan")
    assert ucs["status"] == "success"
    assert ucs["total_waktu_menit"] == 30
    assert ucs["rute_optimal"] == "Pengajuan -> Cek_Polis -> Audit_Fraud -> Persetujuan -> Pencairan"

    bad_ucs = hitung_rute_ucs("TidakAda", "Pencairan")
    assert bad_ucs["status"] == "error"


def test_mcp_stdio_roundtrip():
    async def _run():
        server_path = Path(__file__).resolve().parents[1] / "mcp_server.py"
        params = StdioServerParameters(command=sys.executable, args=[str(server_path)])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = {t.name for t in tools.tools}
                assert {"cek_status_klaim", "hitung_estimasi_manfaat", "hitung_rute_ucs"}.issubset(names)

                res = await session.call_tool("hitung_rute_ucs", {"tahap_awal": "Pengajuan", "tahap_tujuan": "Pencairan"})
                payload = json.loads(res.content[0].text)
                assert payload["total_waktu_menit"] == 30

    asyncio.run(_run())


def test_react_action_parser_and_trimmer():
    sample = (
        "Thought: cek rute\n"
        "Action: hitung_rute_ucs | {\"tahap_awal\": \"Pengajuan\", \"tahap_tujuan\": \"Pencairan\"}\n"
        "Final Answer: Draf prematur yang harus dibuang"
    )
    assert agent_core._parse_action(sample) == (
        "hitung_rute_ucs",
        {"tahap_awal": "Pengajuan", "tahap_tujuan": "Pencairan"},
    )
    trimmed = agent_core._trim_after_action(sample)
    assert "Final Answer:" not in trimmed
    assert "Action: hitung_rute_ucs" in trimmed

    bold_sample = '**Action:** `cek_status_klaim` | `{"no_klaim": "CL-2026-0487"}`'
    assert agent_core._parse_action(bold_sample) == ("cek_status_klaim", {"no_klaim": "CL-2026-0487"})


if __name__ == "__main__":
    for fn in (
        test_seed_chroma_cosine_and_count,
        test_rag_in_domain_citation_and_ood_rejection,
        test_mcp_tools_validation_and_sqlite_logic,
        test_mcp_stdio_roundtrip,
        test_react_action_parser_and_trimmer,
    ):
        fn()
        print(f"PASS: {fn.__name__}")
