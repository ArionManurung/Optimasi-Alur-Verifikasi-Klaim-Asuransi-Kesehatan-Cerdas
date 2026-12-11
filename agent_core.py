"""
Modul Inti Agen ReAct (Milestone 4) untuk Allianz Claim AI Copilot.
Mengintegrasikan Gemini 2.5 Flash, RAG ChromaDB (Milestone 3), dan FastMCP Server.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

import chromadb
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent
CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"
MCP_SERVER_PATH = PROJECT_ROOT / "mcp_server.py"

COLLECTION_NAME = "knowledge_base_klaim_asuransi"
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OOD_THRESHOLD = 0.50
PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite")

_embed_model: Any = None
_collection: Any = None


def _get_embed_model() -> Any:
    """Memuat model SentenceTransformer secara lazy agar import modul tetap ringan."""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def _get_chroma_collection() -> Any:
    """Membuka koleksi ChromaDB secara lazy; otomatis men-seed bila belum tersedia."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        try:
            _collection = client.get_collection(name=COLLECTION_NAME)
        except Exception as exc:
            from seed_chroma import seed_chroma

            try:
                seed_chroma(recompute=False)
                _collection = client.get_collection(name=COLLECTION_NAME)
            except Exception as seed_exc:
                raise RuntimeError(
                    f"Koleksi ChromaDB '{COLLECTION_NAME}' di '{CHROMA_PATH}' belum tersedia "
                    "dan gagal di-seed otomatis. Jalankan 'seed_chroma.py' terlebih dahulu."
                ) from (seed_exc or exc)
    return _collection


def cari_sop_internal(query: str) -> str:
    """Mencari informasi SOP klaim asuransi di ChromaDB dengan filter OOD dan sitasi."""
    if not isinstance(query, str) or not query.strip():
        return "Error: parameter 'query' harus berupa string tidak kosong."

    embed_model = _get_embed_model()
    collection = _get_chroma_collection()

    query_vec = embed_model.encode([query.strip()], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_vec,
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0] if results.get("documents") else []
    metas = results["metadatas"][0] if results.get("metadatas") else []
    dists = results["distances"][0] if results.get("distances") else []

    if not docs:
        return "TIDAK_DITEMUKAN: Korpus SOP kosong atau tidak ada hasil."

    # Konversi cosine distance ke cosine similarity (1 - distance)
    top_similarity = 1.0 - dists[0]
    if top_similarity < OOD_THRESHOLD:
        return (
            f"TIDAK_DITEMUKAN (Out-of-Domain): Skor kemiripan tertinggi ({top_similarity:.4f}) "
            f"berada di bawah ambang batas ({OOD_THRESHOLD}). Informasi tidak tersedia di SOP internal."
        )

    konteks = []
    for doc, meta, dist in zip(docs, metas, dists):
        sim = 1.0 - dist
        if sim >= OOD_THRESHOLD:
            sumber = meta.get("source", "SOP Tidak Diketahui")
            bagian = meta.get("section", "-")
            konteks.append(f"[Sumber: {sumber} | Bagian: {bagian} | Sim: {sim:.2f}]\n{doc}")

    return "\n\n---\n\n".join(konteks)


SYSTEM_PROMPT = """Anda adalah AI Copilot Verifikasi Klaim Asuransi Kesehatan Allianz.
Anda harus menjawab pertanyaan pengguna menggunakan siklus penalaran ReAct (Thought -> Action -> Observation).

ATURAN KETAT:
1. Untuk setiap langkah yang membutuhkan alat, tuliskan HANYA satu pasangan Thought dan Action dalam format persis:
   Thought: <alasan Anda memilih tindakan>
   Action: <nama_alat> | <argumen_json>
   Contoh: Action: cari_sop_internal | {"query": "syarat pengajuan klaim"}
   Contoh: Action: cek_status_klaim | {"no_klaim": "CL-2026-0487"}
   JANGAN menuliskan Observation atau Final Answer pada langkah yang sama ketika Anda memanggil Action.
2. Alat yang tersedia:
   - cari_sop_internal(query: str) -> Mencari aturan/kebijakan di SOP internal (RAG ChromaDB).
   - cek_status_klaim(no_klaim: str) -> Mengecek status klaim nasabah di database (MCP).
   - hitung_estimasi_manfaat(no_klaim: str, persentase_tanggungan: float) -> Menghitung nominal pencairan (MCP; persentase dalam desimal 0.01-1.0, misal 0.8 untuk 80%).
   - hitung_rute_ucs(tahap_awal: str, tahap_tujuan: str) -> Menghitung rute tercepat verifikasi klaim (MCP; node valid: 'Pengajuan', 'Cek_Polis', 'Verifikasi_RS', 'Audit_Fraud', 'Persetujuan', 'Pencairan').
3. Jika hasil alat mengembalikan status "error", baca pesan error-nya dan perbaiki format argumen pada iterasi berikutnya (Self-Correction).
4. GROUNDED CITATIONS: Setiap fakta dari SOP wajib menyertakan sitasi persis seperti [Sumber: SOP_XX_..., Bagian: ...].
5. SAFE REFUSAL: Jika pertanyaan pengguna tampak di luar topik atau tidak Anda yakini jawabannya, tetap verifikasi terlebih dahulu dengan memanggil `cari_sop_internal` satu kali. Jika hasil RAG adalah "TIDAK_DITEMUKAN" dan tidak ada alat MCP yang relevan, JANGAN MENGARANG. Berikan Final Answer yang menyatakan dengan sopan bahwa informasi tidak tersedia dalam basis pengetahuan SOP internal.
6. Jika semua fakta sudah terkumpul dan Anda siap menjawab pengguna, WAJIB awali jawaban Anda dengan teks persis 'Final Answer:' di baris pertama:
   Final Answer: <jawaban lengkap dan terstruktur beserta sitasi>
"""


def _trim_after_action(output_text: str) -> str:
    """Membuang draf Final Answer prematur jika model menuliskannya di langkah yang sama dengan Action."""
    lines = output_text.splitlines()
    trimmed = []
    for line in lines:
        trimmed.append(line)
        if re.match(r"^\s*(?:\*\*)?Action:(?:\*\*)?\s*", line, re.IGNORECASE):
            break
    return "\n".join(trimmed).strip()


def _strip_code_fences(text: str) -> str:
    """Membersihkan pembungkus backtick/markdown di sekitar argumen JSON."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip("`").strip()


def _parse_action(output_text: str) -> Optional[tuple[str, dict[str, Any]]]:
    """
    Mengekstrak (tool_name, args_dict) dari blok Action pada output LLM.
    Mengembalikan None jika tidak ada baris Action.
    """
    action_match = re.search(r"(?im)^\s*(?:\*\*)?Action:(?:\*\*)?\s*(.+)$", output_text)
    if not action_match:
        return None

    raw_action = action_match.group(1).strip()
    if "|" not in raw_action:
        raise ValueError("Pemisah '|' tidak ditemukan. Gunakan format 'Action: nama_alat | {json}'.")

    tool_name, args_str = raw_action.split("|", 1)
    tool_name = tool_name.strip().strip("`")
    args_cleaned = _strip_code_fences(args_str)
    args = json.loads(args_cleaned)
    if not isinstance(args, dict):
        raise ValueError("Argumen alat harus berupa JSON object (misal: {\"no_klaim\": \"CL-2026-0487\"}).")

    return tool_name, args


async def run_react_agent(user_query: str, max_iterations: int = 10) -> dict[str, Any]:
    """Menjalankan siklus ReAct Loop untuk memproses pertanyaan pengguna dengan RAG & FastMCP."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Environment variable GEMINI_API_KEY belum diset.")

    client = genai.Client(api_key=api_key)
    server_params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])

    thought_trace: list[str] = []
    history = f"User Question: {user_query}\n"
    active_model = PRIMARY_MODEL
    candidate_models = [PRIMARY_MODEL, *(m for m in FALLBACK_MODELS if m != PRIMARY_MODEL)]

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            for step in range(1, max_iterations + 1):
                response = None
                start_idx = candidate_models.index(active_model) if active_model in candidate_models else 0
                for model_name in candidate_models[start_idx:]:
                    try:
                        response = client.models.generate_content(
                            model=model_name,
                            contents=history,
                            config=types.GenerateContentConfig(
                                system_instruction=SYSTEM_PROMPT,
                                temperature=0.1,
                                stop_sequences=["Observation:"],
                            ),
                        )
                        active_model = model_name
                        break
                    except genai_errors.ClientError as exc:
                        if exc.code in (404, 429) and model_name != candidate_models[-1]:
                            continue
                        raise

                output_text = (response.text or "").strip() if response else ""

                # Prioritaskan eksekusi Action jika model mengeluarkan Action
                try:
                    parsed = _parse_action(output_text)
                except Exception as exc:
                    thought_trace.append(f"--- Iterasi {step} ---\n{output_text}")
                    obs = f"Error parsing Action: {exc}"
                    thought_trace.append(f"Observation:\n{obs}\n")
                    history += f"\n{output_text}\nObservation: {obs}\n"
                    continue

                if parsed is not None:
                    clean_step = _trim_after_action(output_text)
                    thought_trace.append(f"--- Iterasi {step} ---\n{clean_step}")
                    tool_name, args = parsed
                    try:
                        if tool_name == "cari_sop_internal":
                            obs = cari_sop_internal(**args)
                        else:
                            mcp_result = await session.call_tool(tool_name, arguments=args)
                            obs = mcp_result.content[0].text if mcp_result.content else "{}"
                    except Exception as exc:
                        obs = f"Error eksekusi alat: {exc}. Periksa kembali nama alat dan format JSON."

                    thought_trace.append(f"Observation:\n{obs}\n")
                    history += f"\n{clean_step}\nObservation: {obs}\n"
                    continue

                thought_trace.append(f"--- Iterasi {step} ---\n{output_text}")

                if "Final Answer:" in output_text:
                    final_ans = output_text.split("Final Answer:", 1)[-1].strip()
                    return {"final_answer": final_ans, "trace": thought_trace}

                obs = "Format Action atau Final Answer tidak ditemukan. Gunakan 'Action: nama_alat | {json}' atau 'Final Answer: ...'."
                thought_trace.append(f"Observation:\n{obs}\n")
                history += f"\n{output_text}\nObservation: {obs}\n"

    return {
        "final_answer": "Maaf, batas maksimum iterasi penalaran tercapai sebelum jawaban final ditemukan.",
        "trace": thought_trace,
    }
