# Optimasi Alur Verifikasi Klaim Asuransi Kesehatan Cerdas (Allianz Claim AI Copilot)

Repositori ini mengintegrasikan alur kerja proyek **10S3001 – Kecerdasan Buatan (+P)** hingga **Tugas 4 (Milestone 4)**: **Orkestrasi Agen Cerdas (LLM + RAG ChromaDB + Model Context Protocol / MCP)**.

---

## Arsitektur Sistem (Milestone 4)

1. **LLM & ReAct Agent Loop ([agent_core.py](agent_core.py))**
   - Menggunakan SDK resmi `google-genai` (utama `gemini-2.5-flash` dengan fallback otomatis ke `gemini-3.5-flash` / `gemini-3.5-flash-lite` bila model tidak tersedia atau kuota harian habis).
   - Menjalankan siklus otonom **Thought → Action → Observation → Final Answer** dengan `stop_sequences=["Observation:"]`, prioritas eksekusi `Action` di atas draf jawaban prematur, serta mekanisme *self-correction* saat parameter alat salah.
2. **RAG Vector Knowledge Base ([seed_chroma.py](seed_chroma.py) & `data/`)**
   - Menggunakan **ChromaDB** (`knowledge_base_klaim_asuransi`, metrik `cosine`) berisi **205 chunk** dari korpus SOP klaim asuransi kesehatan (Milestone 3).
   - Fungsi `cari_sop_internal` memakai model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, menyertakan tag sitasi `[Sumber: ... | Bagian: ...]`, dan menerapkan ambang batas *Out-of-Domain* (`OOD_THRESHOLD = 0.50`) untuk penolakan aman (*safe refusal*).
3. **Server Alat Bisnis MCP ([mcp_server.py](mcp_server.py))**
   - Berbasis standar **Model Context Protocol** (`MCPServer` / `FastMCP` kompatibel `mcp 2.x` & `1.x`) melalui transport `stdio`.
   - Terhubung ke database **SQLite** (`data/klaim.db`) dan menyediakan 3 tool dengan validasi Pydantic + regex ketat:
     - `cek_status_klaim(no_klaim)` — validasi format `CL-YYYY-XXXX` & query SQLite.
     - `hitung_estimasi_manfaat(no_klaim, persentase_tanggungan)` — validasi format klaim, `0 < persentase_tanggungan <= 1.0`, status polis aktif, dan batas limit tahunan.
     - `hitung_rute_ucs(tahap_awal, tahap_tujuan)` — menghitung rute verifikasi klaim tercepat berbasis algoritma **Uniform Cost Search** (Milestone 1).
4. **Dashboard Interaktif ([app.py](app.py)) & Skrip Uji Coba ([main.py](main.py))**
   - [main.py](main.py) menjalankan 3 skenario pengujian (Multi-Langkah RAG+MCP, Self-Correction, Penolakan Aman OOD) dan menyimpan jejak penalaran ke [transkrip_uji_coba_m4.txt](transkrip_uji_coba_m4.txt).
   - [app.py](app.py) menyediakan antarmuka web Streamlit dengan menu **Dashboard**, **Data Klaim (SQLite + SOP)**, dan **AI Copilot**.

---

## Cara Menjalankan Proyek

### 1. Sinkronisasi Dependensi
```powershell
uv sync
```

### 2. Mengisi Basis Pengetahuan ChromaDB (Opsional — juga otomatis berjalan saat agent dipanggil)
```powershell
uv run python seed_chroma.py
```

### 3. Mengatur `GEMINI_API_KEY`
```powershell
$env:GEMINI_API_KEY="MASUKKAN_API_KEY_GEMINI_ANDA"
```

### 4. Menjalankan Uji Coba 3 Skenario ReAct & Menghasilkan Transkrip
```powershell
uv run python main.py
```
Hasil lengkap akan tersimpan di `transkrip_uji_coba_m4.txt`.

### 5. Menjalankan Dashboard Web Streamlit
```powershell
uv run streamlit run app.py
```

### 6. Menjalankan Pengujian Otomatis (`pytest`)
```powershell
uv run pytest tests/test_milestone4.py -v
```

---

## Struktur File Utama

```text
Tugas01_Milestone1/
├── agent_core.py              # ReAct Agent Loop, RAG ChromaDB, dan MCP ClientSession
├── mcp_server.py              # Server FastMCP/MCPServer + database SQLite (data/klaim.db)
├── seed_chroma.py             # Seeding ChromaDB dari korpus SOP Milestone 3
├── main.py                    # Runner 3 skenario uji & generator transkrip
├── app.py                     # Dashboard & AI Copilot Streamlit
├── transkrip_uji_coba_m4.txt  # Rekaman Thought-Action-Observation-Final Answer
├── Alianz.py                  # Modul Milestone 1 (Uniform Cost Search)
├── visualisasi_graph.py       # Visualisasi graf UCS (graph_alianz.png)
├── data/
│   ├── corpus/                # Dokumen SOP klaim kesehatan
│   ├── chunks/                # Chunk SOP terstruktur (chunks.jsonl)
│   └── embeddings/            # Vektor embedding SOP (embeddings.jsonl)
└── tests/
    └── test_milestone4.py     # Unit test MCP, SQLite, ChromaDB, dan parser ReAct
```
