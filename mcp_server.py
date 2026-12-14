"""
Server Alat Bisnis FastMCP untuk Orkestrasi Verifikasi Klaim Asuransi Allianz.
Terhubung ke database operasional SQLite (data/klaim.db) serta mesin rute UCS.
"""

from __future__ import annotations

import heapq
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # Fallback untuk mcp < 2.0
    from mcp.server.fastmcp import FastMCP
from pydantic import Field

mcp = FastMCP("AllianzClaimTools")

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "data" / "klaim.db"
CLAIM_ID_PATTERN = re.compile(r"^CL-\d{4}-\d{4}$")

INITIAL_KLAIM_SEED = [
    ("CL-2026-0487", "Siti Nurhaliza", "Kesehatan", "Dalam Proses", 1, 50_000_000, 12_500_000),
    ("CL-2026-0472", "Budi Santoso", "Kesehatan", "Disetujui - Siap Pencairan", 1, 100_000_000, 8_000_000),
    ("CL-2026-0485", "Maria Febriani", "Rawat Inap", "Audit Fraud", 1, 75_000_000, 24_000_000),
    ("CL-2026-0484", "Rizky Hidayat", "Kesehatan", "Selesai", 1, 30_000_000, 4_500_000),
]

GRAPH_ALLIANZ = {
    "Pengajuan": {"Cek_Polis": 5, "Verifikasi_RS": 15},
    "Cek_Polis": {"Pengajuan": 5, "Audit_Fraud": 10},
    "Verifikasi_RS": {"Pengajuan": 15, "Audit_Fraud": 5, "Persetujuan": 20},
    "Audit_Fraud": {"Cek_Polis": 10, "Verifikasi_RS": 5, "Persetujuan": 10},
    "Persetujuan": {"Verifikasi_RS": 20, "Audit_Fraud": 10, "Pencairan": 5},
    "Pencairan": {"Persetujuan": 5},
}


def _get_db_connection() -> sqlite3.Connection:
    """Membuka koneksi SQLite dan memastikan tabel klaim terinisialisasi."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS klaim (
            no_klaim TEXT PRIMARY KEY,
            nasabah TEXT NOT NULL,
            jenis TEXT NOT NULL,
            status TEXT NOT NULL,
            polis_aktif INTEGER NOT NULL,
            limit_tahunan INTEGER NOT NULL,
            klaim_diajukan INTEGER NOT NULL
        )
        """
    )
    count = conn.execute("SELECT COUNT(*) FROM klaim").fetchone()[0]
    if count == 0:
        conn.executemany(
            """
            INSERT INTO klaim (no_klaim, nasabah, jenis, status, polis_aktif, limit_tahunan, klaim_diajukan)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            INITIAL_KLAIM_SEED,
        )
    conn.commit()
    return conn


def _validate_no_klaim(no_klaim: Any) -> Optional[str]:
    """Memvalidasi format nomor klaim CL-YYYY-XXXX; mengembalikan nomor bersih atau None."""
    if not isinstance(no_klaim, str):
        return None
    cleaned = no_klaim.strip().upper()
    if not CLAIM_ID_PATTERN.match(cleaned):
        return None
    return cleaned


def _fetch_klaim(no_klaim: str) -> Optional[dict[str, Any]]:
    """Mengambil satu record klaim dari SQLite berdasarkan no_klaim."""
    with _get_db_connection() as conn:
        row = conn.execute(
            """
            SELECT no_klaim, nasabah, jenis, status, polis_aktif, limit_tahunan, klaim_diajukan
            FROM klaim
            WHERE no_klaim = ?
            """,
            (no_klaim,),
        ).fetchone()
    if row is None:
        return None
    return {
        "nasabah": row["nasabah"],
        "jenis": row["jenis"],
        "status": row["status"],
        "polis_aktif": bool(row["polis_aktif"]),
        "limit_tahunan": int(row["limit_tahunan"]),
        "klaim_diajukan": int(row["klaim_diajukan"]),
    }


@mcp.tool()
def cek_status_klaim(
    no_klaim: str = Field(..., description="Nomor klaim dengan format CL-YYYY-XXXX, contoh: CL-2026-0487")
) -> dict[str, Any]:
    """Mengecek status pemrosesan klaim, status polis, dan nominal pengajuan dari database SQLite."""
    try:
        cleaned_id = _validate_no_klaim(no_klaim)
        if not cleaned_id:
            return {
                "status": "error",
                "message": "Format no_klaim tidak valid. Gunakan format 'CL-YYYY-XXXX' (contoh: CL-2026-0487).",
            }

        data = _fetch_klaim(cleaned_id)
        if not data:
            return {"status": "not_found", "message": f"Data klaim {cleaned_id} tidak ditemukan di database."}

        return {"status": "success", "no_klaim": cleaned_id, "data": data}
    except Exception as exc:
        return {"status": "error", "message": f"Kesalahan internal database: {exc}"}


@mcp.tool()
def hitung_estimasi_manfaat(
    no_klaim: str = Field(..., description="Nomor klaim format CL-YYYY-XXXX"),
    persentase_tanggungan: float = Field(
        ...,
        gt=0.0,
        le=1.0,
        description="Persentase tanggungan polis (0.01 hingga 1.0, misal 0.8 untuk 80%)",
    ),
) -> dict[str, Any]:
    """Menghitung nominal manfaat klaim yang dapat dicairkan berdasarkan limit polis."""
    try:
        cleaned_id = _validate_no_klaim(no_klaim)
        if not cleaned_id:
            return {
                "status": "error",
                "message": "Format no_klaim tidak valid. Gunakan format 'CL-YYYY-XXXX' (contoh: CL-2026-0487).",
            }

        if not isinstance(persentase_tanggungan, (int, float)) or not (0.0 < float(persentase_tanggungan) <= 1.0):
            return {
                "status": "error",
                "message": "persentase_tanggungan harus bernilai antara 0.01 dan 1.0 (misal: 0.8 untuk 80%).",
            }

        data = _fetch_klaim(cleaned_id)
        if not data:
            return {"status": "not_found", "message": f"Klaim {cleaned_id} tidak ditemukan."}

        if not data["polis_aktif"]:
            return {"status": "rejected", "message": "Polis tidak aktif, manfaat tidak dapat dicairkan."}

        nominal_cover = min(data["klaim_diajukan"] * float(persentase_tanggungan), data["limit_tahunan"])
        return {
            "status": "success",
            "no_klaim": cleaned_id,
            "klaim_diajukan": data["klaim_diajukan"],
            "limit_tahunan": data["limit_tahunan"],
            "persentase_tanggungan": float(persentase_tanggungan),
            "estimasi_pencairan": int(nominal_cover),
        }
    except Exception as exc:
        return {"status": "error", "message": f"Gagal menghitung manfaat: {exc}"}


@mcp.tool()
def hitung_rute_ucs(
    tahap_awal: str = Field(..., description="Node awal (contoh: 'Pengajuan')"),
    tahap_tujuan: str = Field(..., description="Node tujuan (contoh: 'Pencairan')"),
) -> dict[str, Any]:
    """Menghitung rute verifikasi klaim tercepat menggunakan algoritma Uniform Cost Search (UCS)."""
    try:
        start = tahap_awal.strip() if isinstance(tahap_awal, str) else ""
        goal = tahap_tujuan.strip() if isinstance(tahap_tujuan, str) else ""
        if start not in GRAPH_ALLIANZ or goal not in GRAPH_ALLIANZ:
            valid_nodes = list(GRAPH_ALLIANZ.keys())
            return {
                "status": "error",
                "message": f"Node tidak valid. Pilihan node yang tersedia: {valid_nodes}",
            }

        pq: list[tuple[int, list[str]]] = [(0, [start])]
        visited: set[str] = set()
        while pq:
            cost, path = heapq.heappop(pq)
            node = path[-1]
            if node == goal:
                return {"status": "success", "rute_optimal": " -> ".join(path), "total_waktu_menit": cost}
            if node not in visited:
                visited.add(node)
                for neighbor, weight in GRAPH_ALLIANZ[node].items():
                    if neighbor not in visited:
                        heapq.heappush(pq, (cost + weight, path + [neighbor]))

        return {"status": "not_found", "message": "Rute tidak ditemukan."}
    except Exception as exc:
        return {"status": "error", "message": f"Gagal menjalankan UCS: {exc}"}


@mcp.tool()
def alokasi_jadwal_verifikator(
    skala: str = Field(
        default="kecil",
        description="Skala masalah penjadwalan: 'kecil' (3 hari, 24 slot) atau 'besar' (7 hari, 84 slot)",
    ),
    metode: str = Field(
        default="csp",
        description="Algoritma optimasi Milestone 2: 'csp' (AC-3 + Backtracking MRV) atau 'ga' (Genetic Algorithm)",
    ),
) -> dict[str, Any]:
    """Mengoptimasi penugasan staf verifikator klaim berdasarkan kualifikasi, eksklusivitas shift, dan batas beban kerja (Milestone 2)."""
    try:
        from src.tugas02_milestone2 import (
            CSPSolver,
            GASolver,
            generate_allianz_problem_large,
            generate_allianz_problem_small,
        )

        skala_clean = (skala or "kecil").strip().lower()
        metode_clean = (metode or "csp").strip().lower()
        if skala_clean not in {"kecil", "besar"}:
            return {"status": "error", "message": "Parameter 'skala' harus 'kecil' atau 'besar'."}
        if metode_clean not in {"csp", "ga"}:
            return {"status": "error", "message": "Parameter 'metode' harus 'csp' atau 'ga'."}

        problem = generate_allianz_problem_small() if skala_clean == "kecil" else generate_allianz_problem_large()
        if metode_clean == "csp":
            assignment, stats = CSPSolver(problem).solve(use_ac3=True)
        else:
            assignment, stats = GASolver(problem, pop_size=60, generations=40, random_seed=42).solve()

        ringkasan = []
        if assignment:
            for var in sorted(assignment, key=lambda v: (v.day, v.shift, v.stage))[:12]:
                staff = assignment[var]
                ringkasan.append(f"Hari {var.day} {var.shift} | {var.stage}: {staff.name} ({staff.id})")

        return {
            "status": "success" if stats.get("solved") else "unfeasible",
            "skala": skala_clean,
            "metode": metode_clean.upper(),
            "total_variabel": len(problem.variables),
            "jumlah_staf": len(problem.all_staff),
            "waktu_eksekusi_ms": stats.get("execution_time_ms"),
            "detail_metrik": {
                k: v
                for k, v in stats.items()
                if k not in {"history_best_fitness", "history_mean_fitness", "history_hard_violations", "violation_details"}
            },
            "contoh_penugasan": ringkasan,
        }
    except Exception as exc:
        return {"status": "error", "message": f"Gagal menjalankan optimasi penjadwalan M2: {exc}"}


if __name__ == "__main__":
    mcp.run()
