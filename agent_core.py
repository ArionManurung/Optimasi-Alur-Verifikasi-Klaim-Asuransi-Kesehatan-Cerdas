"""
Modul Inti Agen ReAct (Milestone 4 & Milestone 5) untuk Allianz Claim AI Copilot.
Mengintegrasikan Google Gemini Streaming API, RAG ChromaDB (Milestone 3),
dan FastMCP Server (SQLite + UCS Milestone 1 + CSP Milestone 2).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Optional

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
FALLBACK_MODELS = ("gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite")

_embed_model: Any = None
_collection: Any = None
_model_lock = threading.Lock()
_warmup_started = False
_FINAL_ANSWER_RE = re.compile(r"(?im)(?:^|\n)\s*(?:\*\*)?Final\s+Answer\s*(?::\*\*|\*\*:|:)\s*")
_ACTION_RE = re.compile(r"(?im)^\s*(?:\*\*)?Action:(?:\*\*)?")


def _get_embed_model() -> Any:
    """Memuat model SentenceTransformer secara lazy dan aman terhadap mode offline."""
    global _embed_model
    if _embed_model is None:
        with _model_lock:
            if _embed_model is None:
                from sentence_transformers import SentenceTransformer

                try:
                    _embed_model = SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)
                except Exception:
                    _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def _get_chroma_collection() -> Any:
    """Membuka koleksi ChromaDB secara lazy; otomatis men-seed bila belum tersedia."""
    global _collection
    if _collection is None:
        with _model_lock:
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


def cari_sop_terstruktur(
    query: str,
    n_results: int = 3,
    threshold: float = OOD_THRESHOLD,
) -> dict[str, Any]:
    """
    Mencari informasi SOP klaim asuransi di ChromaDB dengan filter OOD dan sitasi terstruktur.
    Mengembalikan dict berisi 'text' (untuk prompt ReAct) serta daftar 'chunks' (untuk panel UI).
    """
    if not isinstance(query, str) or not query.strip():
        return {
            "query": query or "",
            "text": "Error: parameter 'query' harus berupa string tidak kosong.",
            "is_ood": False,
            "is_error": True,
            "top_similarity": 0.0,
            "threshold": threshold,
            "chunks": [],
        }

    clean_query = query.strip()
    embed_model = _get_embed_model()
    collection = _get_chroma_collection()

    query_vec = embed_model.encode([clean_query], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_vec,
        n_results=max(1, int(n_results)),
        include=["documents", "metadatas", "distances"],
    )

    ids = results["ids"][0] if results.get("ids") else []
    docs = results["documents"][0] if results.get("documents") else []
    metas = results["metadatas"][0] if results.get("metadatas") else []
    dists = results["distances"][0] if results.get("distances") else []

    if not docs:
        return {
            "query": clean_query,
            "text": "TIDAK_DITEMUKAN: Korpus SOP kosong atau tidak ada hasil.",
            "is_ood": True,
            "is_error": False,
            "top_similarity": 0.0,
            "threshold": threshold,
            "chunks": [],
        }

    top_similarity = 1.0 - dists[0]
    if top_similarity < threshold:
        return {
            "query": clean_query,
            "text": (
                f"TIDAK_DITEMUKAN (Out-of-Domain): Skor kemiripan tertinggi ({top_similarity:.4f}) "
                f"berada di bawah ambang batas ({threshold}). Informasi tidak tersedia di SOP internal."
            ),
            "is_ood": True,
            "is_error": False,
            "top_similarity": round(float(top_similarity), 4),
            "threshold": threshold,
            "chunks": [],
        }

    konteks: list[str] = []
    chunks: list[dict[str, Any]] = []
    for idx, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
        sim = 1.0 - dist
        if sim >= threshold:
            sumber = meta.get("source", "SOP Tidak Diketahui")
            bagian = meta.get("section", "-")
            chunk_id = ids[idx] if idx < len(ids) else f"chunk_{idx}"
            konteks.append(f"[Sumber: {sumber} | Bagian: {bagian} | Sim: {sim:.2f}]\n{doc}")
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": sumber,
                    "section": bagian,
                    "similarity": round(float(sim), 4),
                    "text": doc,
                }
            )

    return {
        "query": clean_query,
        "text": "\n\n---\n\n".join(konteks),
        "is_ood": False,
        "is_error": False,
        "top_similarity": round(float(top_similarity), 4),
        "threshold": threshold,
        "chunks": chunks,
    }


def cari_sop_internal(query: str, threshold: float = OOD_THRESHOLD) -> str:
    """Mencari informasi SOP klaim asuransi di ChromaDB dengan filter OOD dan sitasi."""
    return cari_sop_terstruktur(query=query, n_results=3, threshold=threshold)["text"]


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
   - alokasi_jadwal_verifikator(skala: str, metode: str) -> Mengoptimasi penjadwalan staf verifikator klaim dengan algoritma CSP AC-3+MRV atau GA (MCP; skala: 'kecil'|'besar', metode: 'csp'|'ga').
3. Jika hasil alat mengembalikan status "error", baca pesan error-nya dan perbaiki format argumen pada iterasi berikutnya (Self-Correction).
4. GROUNDED CITATIONS: Setiap fakta dari SOP wajib menyertakan sitasi persis seperti [Sumber: SOP_XX_..., Bagian: ...].
5. SAFE REFUSAL: Jika pertanyaan pengguna tampak di luar topik atau tidak Anda yakini jawabannya, tetap verifikasi terlebih dahulu dengan memanggil `cari_sop_internal` satu kali. Jika hasil RAG adalah "TIDAK_DITEMUKAN" dan tidak ada alat MCP yang relevan, JANGAN MENGARANG. Berikan Final Answer yang menyatakan dengan sopan bahwa informasi tidak tersedia dalam basis pengetahuan SOP internal.
6. MULTI-TURN CONTEXT: Jika terdapat bagian RIWAYAT PERCAKAPAN SEBELUMNYA, manfaatkan konteks nomor klaim, nama nasabah, atau parameter yang sudah dibahas sebelumnya agar percakapan berkesinambungan.
7. Jika semua fakta sudah terkumpul dan Anda siap menjawab pengguna, WAJIB awali jawaban Anda dengan teks persis 'Final Answer:' di baris pertama:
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
        raise ValueError('Argumen alat harus berupa JSON object (misal: {"no_klaim": "CL-2026-0487"}).')

    return tool_name, args


def _split_final_answer(output_text: str) -> Optional[str]:
    """Mengekstrak isi Final Answer secara toleran terhadap variasi format markdown."""
    match = _FINAL_ANSWER_RE.search(output_text or "")
    if not match:
        return None
    return output_text[match.end() :].lstrip()


def _extract_thought(output_text: str) -> str:
    """Mengambil ringkasan blok Thought dari teks langkah ReAct."""
    match = re.search(
        r"(?is)Thought:\s*(.+?)(?=\n\s*(?:\*\*)?Action:|(?:\*\*)?Final\s+Answer(?:\*\*)?:|$)",
        output_text,
    )
    if match:
        return match.group(1).strip()
    return ""


def _extract_plain_text(content: Any) -> str:
    """Menormalisasi konten pesan Gradio (str, list block, atau dict) menjadi teks bersih tanpa <details>."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        text = "\n".join(parts)
    elif isinstance(content, dict) and "text" in content:
        text = str(content["text"])
    else:
        text = str(content or "")

    # Buang blok accordion <details>...</details> & catatan penghentian agar riwayat prompt tetap ringkas
    text = re.sub(r"(?is)<details>.*?</details>", "", text)
    text = re.sub(r"(?im)^>\s*⏹️.*$", "", text)
    return text.strip()


def _format_conversation_history(
    chat_history: Optional[list[dict[str, Any]]],
    max_turns: int = 6,
) -> str:
    """Memformat riwayat sesi multi-turn menjadi konteks percakapan untuk prompt ReAct."""
    if not chat_history:
        return ""

    recent = chat_history[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in recent:
        role = msg.get("role", "")
        if role not in ("user", "assistant"):
            continue
        # Abaikan pesan metadata internal (jika memakai ChatMessage dengan metadata title)
        if msg.get("metadata"):
            continue
        clean = _extract_plain_text(msg.get("content", ""))
        if not clean:
            continue
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {clean}")

    if not lines:
        return ""
    return "RIWAYAT PERCAKAPAN SEBELUMNYA:\n" + "\n".join(lines) + "\n\n"


def _summarize_tool_result(obs_text: str) -> tuple[str, str]:
    """Menentukan status singkat ('success'|'error'|'not_found'|'ood') dan ringkasan hasil alat."""
    stripped = obs_text.strip()
    if stripped.startswith("TIDAK_DITEMUKAN"):
        return "ood", "Tidak ditemukan di SOP (Out-of-Domain)"
    if stripped.startswith("Error"):
        return "error", stripped[:140]
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict) and "status" in payload:
            status = str(payload["status"])
            msg = payload.get("message") or payload.get("rute_optimal") or f"status={status}"
            return status, str(msg)[:140]
    except Exception:
        pass
    return "success", f"{len(stripped)} karakter konteks terambil"


async def _iter_gemini_stream_async(
    client: genai.Client,
    model_name: str,
    contents: str,
    config: types.GenerateContentConfig,
) -> AsyncIterator[str]:
    """Mengalirkan chunk teks dari google-genai generate_content_stream secara non-blocking."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    stop_event = threading.Event()

    def _worker() -> None:
        try:
            stream = client.models.generate_content_stream(
                model=model_name,
                contents=contents,
                config=config,
            )
            for chunk in stream:
                if stop_event.is_set():
                    break
                txt = getattr(chunk, "text", None)
                if txt:
                    loop.call_soon_threadsafe(queue.put_nowait, ("chunk", txt))
            loop.call_soon_threadsafe(queue.put_nowait, ("end", None))
        except Exception as exc:
            if not stop_event.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    try:
        while True:
            kind, payload = await queue.get()
            if kind == "chunk":
                yield payload
            elif kind == "error":
                raise payload
            else:
                break
    finally:
        stop_event.set()


class _MCPSessionRunner:
    """Mengelola koneksi FastMCP stdio di task terpisah agar TaskGroup AnyIO tidak membungkus yield."""

    def __init__(self, server_params: StdioServerParameters) -> None:
        self._server_params = server_params
        self._req_queue: Optional[asyncio.Queue[Optional[tuple[str, dict[str, Any], asyncio.Future[str]]]]] = None
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._ready_future: Optional[asyncio.Future[None]] = None

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Menjalankan pemanggilan alat MCP secara aman melalui antrean task terisolasi."""
        if self._worker_task is None:
            loop = asyncio.get_running_loop()
            self._req_queue = asyncio.Queue()
            self._ready_future = loop.create_future()
            self._worker_task = asyncio.create_task(self._run())
            await self._ready_future

        assert self._req_queue is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()
        await self._req_queue.put((tool_name, arguments, fut))
        return await fut

    async def _run(self) -> None:
        assert self._req_queue is not None and self._ready_future is not None
        try:
            async with stdio_client(self._server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    if not self._ready_future.done():
                        self._ready_future.set_result(None)
                    while True:
                        item = await self._req_queue.get()
                        if item is None:
                            break
                        tool_name, arguments, fut = item
                        try:
                            mcp_result = await session.call_tool(tool_name, arguments=arguments)
                            obs = mcp_result.content[0].text if mcp_result.content else "{}"
                            if not fut.done():
                                fut.set_result(obs)
                        except Exception as exc:
                            if not fut.done():
                                fut.set_exception(exc)
        except BaseException as exc:
            if not self._ready_future.done():
                self._ready_future.set_exception(exc)
            while not self._req_queue.empty():
                item = self._req_queue.get_nowait()
                if item is not None and not item[2].done():
                    item[2].set_exception(RuntimeError(f"Sesi MCP terhenti: {exc}"))

    async def close(self) -> None:
        """Menutup sesi MCP dan worker task dengan aman tanpa membocorkan error teardown AnyIO."""
        if self._worker_task is None:
            return
        if self._req_queue is not None:
            await self._req_queue.put(None)
        try:
            await asyncio.wait_for(self._worker_task, timeout=5.0)
        except BaseException:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except BaseException:
                pass
        self._worker_task = None


async def stream_react_agent(
    user_query: str,
    chat_history: Optional[list[dict[str, Any]]] = None,
    max_iterations: int = 10,
    api_key: Optional[str] = None,
    preferred_model: Optional[str] = None,
    ood_threshold: float = OOD_THRESHOLD,
) -> AsyncIterator[dict[str, Any]]:
    """
    Generator asinkron siklus ReAct Loop dengan streaming token jawaban,
    pelacakan grounded sources, indikator status alat MCP, dan konteks multi-turn.
    """
    resolved_key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY belum diset. Masukkan API key di panel konfigurasi atau environment variable."
        )

    clean_query = (user_query or "").strip()
    if not clean_query:
        raise ValueError("Pertanyaan pengguna tidak boleh kosong.")

    client = genai.Client(api_key=resolved_key)
    server_params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])

    thought_trace: list[str] = []
    trace_steps: list[dict[str, Any]] = []
    collected_sources: dict[str, dict[str, Any]] = {}
    mcp_calls: list[dict[str, Any]] = []
    ood_triggered = False

    history_prefix = _format_conversation_history(chat_history)
    history = f"{history_prefix}User Question: {clean_query}\n"

    primary = (preferred_model or PRIMARY_MODEL).strip() or PRIMARY_MODEL
    candidate_models = [primary, *(m for m in FALLBACK_MODELS if m != primary)]
    active_model = candidate_models[0]

    def _snapshot(stage: str, **extra: Any) -> dict[str, Any]:
        sorted_sources = sorted(
            collected_sources.values(),
            key=lambda c: c.get("similarity", 0.0),
            reverse=True,
        )
        data = {
            "stage": stage,
            "trace": list(thought_trace),
            "trace_steps": list(trace_steps),
            "sources": sorted_sources,
            "mcp_calls": list(mcp_calls),
            "model_used": active_model,
            "ood_triggered": ood_triggered,
        }
        data.update(extra)
        return data

    yield _snapshot("init", status_text="Menghubungkan ke FastMCP Server & ChromaDB...", partial_answer="")

    mcp_runner = _MCPSessionRunner(server_params)
    try:
        for step in range(1, max_iterations + 1):
                step_buffer = ""
                start_idx = candidate_models.index(active_model) if active_model in candidate_models else 0
                stream_succeeded = False

                for model_name in candidate_models[start_idx:]:
                    step_buffer = ""
                    yield _snapshot(
                        "thinking",
                        iteration=step,
                        status_text=f"Iterasi {step}/{max_iterations}: Menalar dengan {model_name}...",
                        partial_answer="",
                    )
                    try:
                        config = types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=0.1,
                            stop_sequences=["Observation:"],
                        )
                        last_thought_emit = 0.0
                        async for delta in _iter_gemini_stream_async(client, model_name, history, config):
                            step_buffer += delta
                            has_action = bool(_ACTION_RE.search(step_buffer))
                            live_answer = _split_final_answer(step_buffer)
                            if not has_action and live_answer is not None:
                                yield _snapshot(
                                    "answer_token",
                                    iteration=step,
                                    status_text=f"Mengalirkan jawaban final ({model_name})...",
                                    partial_answer=live_answer,
                                )
                            else:
                                now = time.monotonic()
                                if now - last_thought_emit >= 0.20:
                                    live_thought = _extract_thought(step_buffer)
                                    if live_thought:
                                        last_thought_emit = now
                                        preview = live_thought[:140] + ("..." if len(live_thought) > 140 else "")
                                        yield _snapshot(
                                            "thinking",
                                            iteration=step,
                                            status_text=f"Iterasi {step}/{max_iterations}: {preview}",
                                            partial_answer="",
                                            partial_thought=live_thought,
                                        )
                        active_model = model_name
                        stream_succeeded = True
                        break
                    except genai_errors.ClientError as exc:
                        if exc.code in (404, 429) and model_name != candidate_models[-1]:
                            continue
                        raise

                if not stream_succeeded:
                    raise RuntimeError("Seluruh model Gemini kandidat gagal merespons.")

                output_text = step_buffer.strip()

                try:
                    parsed = _parse_action(output_text)
                except Exception as exc:
                    thought_trace.append(f"--- Iterasi {step} ---\n{output_text}")
                    obs = f"Error parsing Action: {exc}"
                    thought_trace.append(f"Observation:\n{obs}\n")
                    trace_steps.append(
                        {
                            "iteration": step,
                            "thought": _extract_thought(output_text),
                            "action": "PARSE_ERROR",
                            "args": {},
                            "observation": obs,
                            "tool_type": "Parser",
                            "status": "error",
                            "latency_ms": 0.0,
                        }
                    )
                    history += f"\n{output_text}\nObservation: {obs}\n"
                    yield _snapshot(
                        "tool_result",
                        iteration=step,
                        status_text=f"Iterasi {step}: Format Action diperbaiki (self-correction)...",
                        partial_answer="",
                    )
                    continue

                if parsed is not None:
                    clean_step = _trim_after_action(output_text)
                    thought_trace.append(f"--- Iterasi {step} ---\n{clean_step}")
                    tool_name, args = parsed
                    tool_type = "RAG ChromaDB" if tool_name == "cari_sop_internal" else "MCP Tool"

                    yield _snapshot(
                        "tool_start",
                        iteration=step,
                        tool_name=tool_name,
                        args=args,
                        status_text=f"Iterasi {step}: Memanggil {tool_type} `{tool_name}`...",
                        partial_answer="",
                    )

                    t0 = time.perf_counter()
                    try:
                        if tool_name == "cari_sop_internal":
                            rag_res = await asyncio.to_thread(
                                cari_sop_terstruktur,
                                str(args.get("query", "")),
                                3,
                                ood_threshold,
                            )
                            obs = rag_res["text"]
                            if rag_res.get("is_ood"):
                                ood_triggered = True
                            for ch in rag_res.get("chunks", []):
                                collected_sources[ch["chunk_id"]] = ch
                        else:
                            obs = await mcp_runner.call_tool(tool_name, arguments=args)
                    except Exception as exc:
                        obs = f"Error eksekusi alat: {exc}. Periksa kembali nama alat dan format JSON."
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                    tool_status, summary = _summarize_tool_result(obs)
                    mcp_calls.append(
                        {
                            "iteration": step,
                            "tool_name": tool_name,
                            "tool_type": tool_type,
                            "args": args,
                            "status": tool_status,
                            "latency_ms": latency_ms,
                            "summary": summary,
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                        }
                    )
                    trace_steps.append(
                        {
                            "iteration": step,
                            "thought": _extract_thought(clean_step),
                            "action": tool_name,
                            "args": args,
                            "observation": obs,
                            "tool_type": tool_type,
                            "status": tool_status,
                            "latency_ms": latency_ms,
                        }
                    )

                    thought_trace.append(f"Observation:\n{obs}\n")
                    history += f"\n{clean_step}\nObservation: {obs}\n"

                    yield _snapshot(
                        "tool_result",
                        iteration=step,
                        tool_name=tool_name,
                        status_text=f"Iterasi {step}: `{tool_name}` selesai ({latency_ms} ms — {tool_status}).",
                        partial_answer="",
                    )
                    continue

                thought_trace.append(f"--- Iterasi {step} ---\n{output_text}")

                final_ans = _split_final_answer(output_text)
                if final_ans is not None:
                    final_ans = final_ans.strip()
                    trace_steps.append(
                        {
                            "iteration": step,
                            "thought": _extract_thought(output_text) or "Menyintesis jawaban akhir tervalidasi.",
                            "action": "Final Answer",
                            "args": {},
                            "observation": "Jawaban dikirim ke pengguna.",
                            "tool_type": "Synthesis",
                            "status": "success",
                            "latency_ms": 0.0,
                        }
                    )
                    yield _snapshot(
                        "done",
                        iteration=step,
                        status_text=f"Selesai dalam {step} iterasi ({active_model}).",
                        partial_answer=final_ans,
                    )
                    return

                obs = "Format Action atau Final Answer tidak ditemukan. Gunakan 'Action: nama_alat | {json}' atau 'Final Answer: ...'."
                thought_trace.append(f"Observation:\n{obs}\n")
                trace_steps.append(
                    {
                        "iteration": step,
                        "thought": _extract_thought(output_text),
                        "action": "FORMAT_RECOVERY",
                        "args": {},
                        "observation": obs,
                        "tool_type": "Validator",
                        "status": "error",
                        "latency_ms": 0.0,
                    }
                )
                history += f"\n{output_text}\nObservation: {obs}\n"

        fallback_ans = "Maaf, batas maksimum iterasi penalaran tercapai sebelum jawaban final ditemukan."
        yield _snapshot(
            "done",
            iteration=max_iterations,
            status_text="Batas iterasi maksimum tercapai.",
            partial_answer=fallback_ans,
        )
    finally:
        await mcp_runner.close()


async def run_react_agent(
    user_query: str,
    max_iterations: int = 10,
    chat_history: Optional[list[dict[str, Any]]] = None,
    api_key: Optional[str] = None,
    preferred_model: Optional[str] = None,
    ood_threshold: float = OOD_THRESHOLD,
) -> dict[str, Any]:
    """Menjalankan siklus ReAct Loop secara non-streaming (kompatibel dengan main.py & unit test)."""
    final_snapshot: dict[str, Any] = {
        "partial_answer": "",
        "trace": [],
        "trace_steps": [],
        "sources": [],
        "mcp_calls": [],
        "model_used": preferred_model or PRIMARY_MODEL,
        "ood_triggered": False,
    }
    async for event in stream_react_agent(
        user_query=user_query,
        chat_history=chat_history,
        max_iterations=max_iterations,
        api_key=api_key,
        preferred_model=preferred_model,
        ood_threshold=ood_threshold,
    ):
        final_snapshot = event

    return {
        "final_answer": final_snapshot.get("partial_answer", ""),
        "trace": final_snapshot.get("trace", []),
        "trace_steps": final_snapshot.get("trace_steps", []),
        "sources": final_snapshot.get("sources", []),
        "mcp_calls": final_snapshot.get("mcp_calls", []),
        "model_used": final_snapshot.get("model_used", PRIMARY_MODEL),
        "ood_triggered": final_snapshot.get("ood_triggered", False),
    }


def start_background_rag_warmup() -> None:
    """Memulai pemanasan model embedding & ChromaDB di thread terpisah agar query pertama non-blocking."""
    global _warmup_started
    if _warmup_started:
        return
    _warmup_started = True

    def _warm() -> None:
        try:
            _get_chroma_collection()
            _get_embed_model()
        except Exception:
            pass

    threading.Thread(target=_warm, daemon=True, name="rag-warmup").start()


async def probe_system_health() -> dict[str, Any]:
    """Memeriksa kesehatan subsistem RAG ChromaDB, SQLite, dan FastMCP Server secara non-blocking."""
    health: dict[str, Any] = {
        "checked_at": datetime.now().strftime("%H:%M:%S"),
        "chroma_ok": False,
        "chroma_count": 0,
        "sqlite_ok": False,
        "sqlite_count": 0,
        "mcp_ok": False,
        "mcp_tools": [],
        "mcp_latency_ms": 0.0,
        "embed_ready": _embed_model is not None,
        "api_key_present": bool((os.environ.get("GEMINI_API_KEY") or "").strip()),
    }

    def _check_chroma() -> int:
        col = _get_chroma_collection()
        return int(col.count())

    try:
        health["chroma_count"] = await asyncio.to_thread(_check_chroma)
        health["chroma_ok"] = health["chroma_count"] > 0
    except Exception as exc:
        health["chroma_error"] = str(exc)

    def _check_sqlite() -> int:
        from mcp_server import _get_db_connection

        with _get_db_connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM klaim").fetchone()[0])

    try:
        health["sqlite_count"] = await asyncio.to_thread(_check_sqlite)
        health["sqlite_ok"] = True
    except Exception as exc:
        health["sqlite_error"] = str(exc)

    t0 = time.perf_counter()
    try:
        server_params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER_PATH)])
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_res = await session.list_tools()
                health["mcp_tools"] = [t.name for t in tools_res.tools]
                health["mcp_ok"] = len(health["mcp_tools"]) >= 3
    except Exception as exc:
        health["mcp_error"] = str(exc)
    health["mcp_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    return health
