import os
import json
import asyncio
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# 1. Inisialisasi RAG ChromaDB (Sesuai Milestone 3)
CHROMA_PATH = "./data/chroma_db"
COLLECTION_NAME = "knowledge_base_klaim_asuransi"
OOD_THRESHOLD = 0.50

embed_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_collection(name=COLLECTION_NAME)


def cari_sop_internal(query: str) -> str:
    """Mencari informasi SOP klaim asuransi di ChromaDB dengan filter OOD dan sitasi."""
    query_vec = embed_model.encode([query], normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=query_vec,
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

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


# 2. System Prompt ReAct
SYSTEM_PROMPT = """Anda adalah AI Copilot Verifikasi Klaim Asuransi Kesehatan Allianz.
Anda harus menjawab pertanyaan pengguna menggunakan siklus penalaran ReAct (Thought -> Action -> Observation).

ATURAN KETAT:
1. Untuk setiap langkah, tuliskan pemikiran Anda dalam format:
   Thought: <alasan Anda memilih tindakan>
   Action: <nama_alat> | <argumen_json>
   Contoh: Action: cari_sop_internal | {"query": "syarat pengajuan klaim"}
   Contoh: Action: cek_status_klaim | {"no_klaim": "CL-2026-0487"}
2. Alat yang tersedia:
   - cari_sop_internal(query: str) -> Mencari aturan/kebijakan di SOP internal (RAG ChromaDB).
   - cek_status_klaim(no_klaim: str) -> Mengecek status klaim nasabah di database (MCP).
   - hitung_estimasi_manfaat(no_klaim: str, persentase_tanggungan: float) -> Menghitung nominal pencairan (MCP).
   - hitung_rute_ucs(tahap_awal: str, tahap_tujuan: str) -> Menghitung rute tercepat verifikasi klaim (MCP).
3. Jika hasil alat mengembalikan "error", baca pesan error-nya dan perbaiki format argumen pada iterasi berikutnya (Self-Correction).
4. GROUNDED CITATIONS: Setiap fakta dari SOP wajib menyertakan sitasi persis seperti [Sumber: SOP_XX_..., Bagian: ...].
5. SAFE REFUSAL: Jika hasil RAG adalah "TIDAK_DITEMUKAN" dan tidak ada alat MCP yang relevan, JANGAN MENGARANG. Berikan Final Answer yang menyatakan dengan sopan bahwa informasi tidak tersedia dalam basis pengetahuan SOP internal.
6. Jika sudah siap menjawab pengguna, akhiri dengan format:
   Final Answer: <jawaban lengkap dan terstruktur beserta sitasi>
"""


async def run_react_agent(user_query: str, max_iterations: int = 6) -> dict:
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    server_params = StdioServerParameters(command="uv", args=["run", "python", "mcp_server.py"])

    thought_trace = []
    history = f"User Question: {user_query}\n"

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            for step in range(1, max_iterations + 1):
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=history,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.1,
                    ),
                )
                output_text = response.text.strip()
                thought_trace.append(f"--- Iterasi {step} ---\n{output_text}")

                if "Final Answer:" in output_text:
                    final_ans = output_text.split("Final Answer:")[-1].strip()
                    return {"final_answer": final_ans, "trace": thought_trace}

                # Parsing Action
                action_line = [line for line in output_text.splitlines() if line.startswith("Action:")]
                if not action_line:
                    history += f"\n{output_text}\nObservation: Format Action tidak ditemukan. Gunakan format 'Action: nama_alat | {{json}}'.\n"
                    continue

                try:
                    raw_action = action_line[-1].replace("Action:", "").strip()
                    tool_name, args_str = raw_action.split("|", 1)
                    tool_name = tool_name.strip()
                    args = json.loads(args_str.strip())

                    if tool_name == "cari_sop_internal":
                        obs = cari_sop_internal(**args)
                    else:
                        mcp_result = await session.call_tool(tool_name, arguments=args)
                        obs = mcp_result.content[0].text
                except Exception as e:
                    obs = f"Error eksekusi alat: {str(e)}. Periksa kembali nama alat dan format JSON."

                thought_trace.append(f"Observation:\n{obs}\n")
                history += f"\n{output_text}\nObservation: {obs}\n"

    return {
        "final_answer": "Maaf, batas maksimum iterasi penalaran tercapai sebelum jawaban final ditemukan.",
        "trace": thought_trace,
    }