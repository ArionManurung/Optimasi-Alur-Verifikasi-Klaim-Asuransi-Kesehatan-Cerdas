# Optimasi Alur Verifikasi Klaim Asuransi Kesehatan Cerdas (Allianz Claim AI Copilot)

Repositori proyek terpadu **10S3001 – Kecerdasan Buatan (+P)** hingga **Tugas 5 (Milestone 5)**: **Purwarupa Antarmuka Web Interaktif Berbasis Gradio & Integrasi Sistem End-to-End (Milestone 1 s.d. Milestone 5)**.

---

## Arsitektur Terintegrasi (Milestone 1 – Milestone 5)

1. **Milestone 1 — Pencarian Ruang Keadaan / Routing Optimal ([Alianz.py](Alianz.py) & [visualisasi_graph.py](visualisasi_graph.py))**
   - Algoritma **Uniform Cost Search (UCS)** untuk mencari rute verifikasi klaim tercepat (`Pengajuan -> Cek_Polis -> Audit_Fraud -> Persetujuan -> Pencairan`, total **30 menit** vs **40 menit** jalur konvensional).
2. **Milestone 2 — Pemecahan Batasan Penjadwalan Verifikator ([src/tugas02_milestone2/](src/tugas02_milestone2/))**
   - **CSP Solver (`CSPSolver`)**: Propagasi kendala **AC-3** + **Backtracking Search** dengan heuristik **MRV (Minimum Remaining Values)**, *Degree Heuristic*, dan **LCV**.
   - **Genetic Algorithm (`GASolver`)**: Seleksi turnamen, *two-point crossover*, mutasi domain, dan elitisme.
3. **Milestone 3 — Basis Pengetahuan Korpus & Vector Semantic Search ([seed_chroma.py](seed_chroma.py) & `data/`)**
   - **ChromaDB** (`knowledge_base_klaim_asuransi`, metrik `cosine`) berisi **205 chunk** dari 12 dokumen SOP utama Allianz dengan model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi) serta ambang batas *Out-of-Domain* (`OOD_THRESHOLD = 0.50`).
4. **Milestone 4 — Orkestrasi Agen ReAct & Server Alat Bisnis FastMCP ([agent_core.py](agent_core.py) & [mcp_server.py](mcp_server.py))**
   - Agen otonom **Thought → Action → Observation → Final Answer** berbasis SDK resmi `google-genai` (`gemini-2.5-flash` + fallback otomatis `gemini-3.5-flash` / `gemini-3.5-flash-lite`), *self-correction*, sitasi *grounded*, dan *safe refusal*.
   - Server **FastMCP** (`mcp_server.py`, transport `stdio`) terhubung ke database **SQLite** (`data/klaim.db`) dengan 4 alat tervalidasi Pydantic + regex:
     - `cek_status_klaim(no_klaim)`
     - `hitung_estimasi_manfaat(no_klaim, persentase_tanggungan)`
     - `hitung_rute_ucs(tahap_awal, tahap_tujuan)`
     - `alokasi_jadwal_verifikator(skala, metode)`
5. **Milestone 5 — Antarmuka Web Interaktif Gradio & Human-Agency ([app.py](app.py))**
   - Dibangun menggunakan `gr.Blocks` & `gr.Chatbot` (Gradio 6.x) dengan `demo.queue()` non-blocking dan 4 tab terintegrasi:
     - **Tab 1 (`AI Copilot & Transparansi ReAct`)**: Streaming token jawaban final secara *real-time*, manajemen sesi *multi-turn*, panel kutipan dokumen terhubung (*Grounded Sources*) interaktif dengan skor relevansi, *accordion* jejak pemikiran agen (`<details>` terstruktur di chat + `gr.Accordion`), indikator status server & eksekusi alat MCP (*Online/Offline*, *Idle / Memanggil Tool / Selesai / Error*, serta riwayat panggilan per respons), 5 skenario cepat + `gr.Examples`, kontrol *Human-in-the-Loop* (Stop/Batal dengan pembersihan UI, Reset Sesi, Ambang OOD, pemilihan model, API key opsional per sesi, dan ekspor log audit `.md`).
     - **Tab 2 (`M1: Optimasi Rute UCS`)**: Simulator interaktif rute UCS + visualisasi graf.
     - **Tab 3 (`M2: Penjadwalan CSP & GA`)**: Simulator penjadwalan staf evaluator klaim skala kecil (24 slot) & besar (84 slot).
     - **Tab 4 (`M3 & M4: RAG SOP & Data Klaim`)**: Inspektor pencarian semantik ChromaDB + uji OOD, katalog korpus SOP, grafik distribusi status klaim SQLite, serta pembaruan status klaim *Human-in-the-Loop*.

---

## Cara Menjalankan Proyek (Peluncuran Lokal)

### 1. Sinkronisasi Dependensi
```powershell
uv sync
```

### 2. Mengatur `GEMINI_API_KEY`
```powershell
$env:GEMINI_API_KEY="MASUKKAN_API_KEY_GEMINI_ANDA"
```
*(Alternatif: API key juga dapat dimasukkan secara aman per sesi melalui accordion **⚙️ Kontrol Human-Agency & Konfigurasi Sesi** di antarmuka web.)*

### 3. Mengisi Basis Pengetahuan ChromaDB (Opsional — otomatis berjalan jika belum ada)
```powershell
uv run python seed_chroma.py
```

### 4. Menjalankan Aplikasi Web Gradio (Milestone 5)
```powershell
uv run python app.py
```
Atau langsung menggunakan interpreter virtual environment:
```powershell
.venv\Scripts\python.exe app.py
```
Aplikasi web akan aktif secara lokal pada **`http://127.0.0.1:7860`** (port dapat diatur via `GRADIO_SERVER_PORT`).

### 5. Menjalankan Pengujian Otomatis
```powershell
# Uji Milestone 4 (ChromaDB, SQLite, FastMCP stdio, parser ReAct)
.venv\Scripts\python.exe tests\test_milestone4.py

# Uji Milestone 5 (Streaming ReAct, Multi-Turn, Grounded Sources, 4 MCP Tools, Handler Gradio)
.venv\Scripts\python.exe tests\test_milestone5.py

# Uji Milestone 2 (CSP AC-3+MRV & Genetic Algorithm)
.venv\Scripts\python.exe -c "import tests.test_solver as t; t.test_ac3_domain_reduction(); t.test_csp_backtracking_small_problem(); t.test_ga_solver_small_problem(); t.test_edge_case_unsatisfiable_overconstrained(); t.test_edge_case_empty_domain(); t.test_edge_case_single_variable(); t.test_csp_and_ga_large_scale_stability(); print('M2 ALL PASS')"
```

### 6. Menjalankan Skrip Transkrip Uji Coba CLI (Milestone 4)
```powershell
uv run python main.py
```

---

## Struktur File Utama

```text
Tugas01_Milestone1/
├── app.py                     # Aplikasi Web Gradio (M5) — gr.Blocks, gr.Chatbot, Streaming & M1-M4 Tabs
├── agent_core.py              # ReAct Streaming Loop, Multi-Turn, Grounded RAG & MCP ClientSession
├── mcp_server.py              # Server FastMCP + SQLite (data/klaim.db) + M1 UCS + M2 CSP Tool
├── seed_chroma.py             # Seeding ChromaDB dari korpus SOP Milestone 3 (205 chunk, cosine)
├── main.py                    # Runner 3 skenario uji CLI & generator transkrip
├── Alianz.py                  # Modul Milestone 1 (Uniform Cost Search)
├── visualisasi_graph.py       # Visualisasi graf UCS (graph_alianz.png)
├── src/
│   └── tugas02_milestone2/    # Modul Milestone 2 (CSP AC-3+MRV & Genetic Algorithm)
├── data/
│   ├── corpus/                # Dokumen SOP klaim kesehatan
│   ├── chunks/                # Chunk SOP terstruktur (chunks.jsonl)
│   └── embeddings/            # Vektor embedding SOP (embeddings.jsonl)
└── tests/
    ├── test_solver.py         # Unit test Milestone 2 (CSP & GA)
    ├── test_milestone4.py     # Unit test Milestone 4 (MCP, SQLite, ChromaDB, ReAct parser)
    └── test_milestone5.py     # Unit & integration test Milestone 5 (Streaming, Multi-Turn, Gradio UI)
```
