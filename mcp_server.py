from mcp.server.fastmcp import FastMCP
from pydantic import Field
import heapq
import re

mcp = FastMCP("AllianzClaimTools")

# Simulasi Database Operasional Klaim (mengacu pada data di app.py Milestone 1)
DB_KLAIM = {
    "CL-2026-0487": {
        "nasabah": "Siti Nurhaliza",
        "jenis": "Kesehatan",
        "status": "Dalam Proses",
        "polis_aktif": True,
        "limit_tahunan": 50000000,
        "klaim_diajukan": 12500000,
    },
    "CL-2026-0472": {
        "nasabah": "Budi Santoso",
        "jenis": "Kesehatan",
        "status": "Disetujui - Siap Pencairan",
        "polis_aktif": True,
        "limit_tahunan": 100000000,
        "klaim_diajukan": 8000000,
    },
}

GRAPH_ALLIANZ = {
    "Pengajuan": {"Cek_Polis": 5, "Verifikasi_RS": 15},
    "Cek_Polis": {"Pengajuan": 5, "Audit_Fraud": 10},
    "Verifikasi_RS": {"Pengajuan": 15, "Audit_Fraud": 5, "Persetujuan": 20},
    "Audit_Fraud": {"Cek_Polis": 10, "Verifikasi_RS": 5, "Persetujuan": 10},
    "Persetujuan": {"Verifikasi_RS": 20, "Audit_Fraud": 10, "Pencairan": 5},
    "Pencairan": {"Persetujuan": 5},
}


@mcp.tool()
def cek_status_klaim(
    no_klaim: str = Field(..., description="Nomor klaim dengan format CL-YYYY-XXXX, contoh: CL-2026-0487")
) -> dict:
    """Mengecek status pemrosesan klaim, status polis, dan nominal pengajuan dari database."""
    try:
        if not isinstance(no_klaim, str) or not re.match(r"^CL-\d{4}-\d{4}$", no_klaim.strip()):
            return {
                "status": "error",
                "message": "Format no_klaim tidak valid. Gunakan format 'CL-YYYY-XXXX' (contoh: CL-2026-0487)."
            }

        data = DB_KLAIM.get(no_klaim.strip())
        if not data:
            return {"status": "not_found", "message": f"Data klaim {no_klaim} tidak ditemukan di database."}

        return {"status": "success", "no_klaim": no_klaim, "data": data}
    except Exception as e:
        return {"status": "error", "message": f"Kesalahan internal database: {str(e)}"}


@mcp.tool()
def hitung_estimasi_manfaat(
    no_klaim: str = Field(..., description="Nomor klaim format CL-YYYY-XXXX"),
    persentase_tanggungan: float = Field(..., description="Persentase tanggungan polis (0.0 hingga 1.0, misal 0.8 untuk 80%)")
) -> dict:
    """Menghitung nominal manfaat klaim yang dapat dicairkan berdasarkan limit polis."""
    try:
        if not (0.0 < persentase_tanggungan <= 1.0):
            return {
                "status": "error",
                "message": "persentase_tanggungan harus bernilai antara 0.01 dan 1.0 (misal: 0.8 untuk 80%)."
            }

        data = DB_KLAIM.get(no_klaim.strip())
        if not data:
            return {"status": "not_found", "message": f"Klaim {no_klaim} tidak ditemukan."}

        if not data["polis_aktif"]:
            return {"status": "rejected", "message": "Polis tidak aktif, manfaat tidak dapat dicairkan."}

        nominal_cover = min(data["klaim_diajukan"] * persentase_tanggungan, data["limit_tahunan"])
        return {
            "status": "success",
            "no_klaim": no_klaim,
            "klaim_diajukan": data["klaim_diajukan"],
            "estimasi_pencairan": int(nominal_cover),
        }
    except Exception as e:
        return {"status": "error", "message": f"Gagal menghitung manfaat: {str(e)}"}


@mcp.tool()
def hitung_rute_ucs(
    tahap_awal: str = Field(..., description="Node awal (contoh: 'Pengajuan')"),
    tahap_tujuan: str = Field(..., description="Node tujuan (contoh: 'Pencairan')")
) -> dict:
    """Menghitung rute verifikasi klaim tercepat menggunakan algoritma Uniform Cost Search (UCS)."""
    try:
        if tahap_awal not in GRAPH_ALLIANZ or tahap_tujuan not in GRAPH_ALLIANZ:
            valid_nodes = list(GRAPH_ALLIANZ.keys())
            return {
                "status": "error",
                "message": f"Node tidak valid. Pilihan node yang tersedia: {valid_nodes}"
            }

        pq = [(0, [tahap_awal])]
        visited = set()
        while pq:
            cost, path = heapq.heappop(pq)
            node = path[-1]
            if node == tahap_tujuan:
                return {"status": "success", "rute_optimal": " -> ".join(path), "total_waktu_menit": cost}
            if node not in visited:
                visited.add(node)
                for neighbor, weight in GRAPH_ALLIANZ[node].items():
                    if neighbor not in visited:
                        heapq.heappush(pq, (cost + weight, path + [neighbor]))

        return {"status": "not_found", "message": "Rute tidak ditemukan."}
    except Exception as e:
        return {"status": "error", "message": f"Gagal menjalankan UCS: {str(e)}"}


if __name__ == "__main__":
    mcp.run()