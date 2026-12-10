import asyncio
from agent_core import run_react_agent

SKENARIO_UJI = [
    (
        "Skenario 1: Multi-Langkah (RAG + MCP)",
        "Tolong cek status klaim CL-2026-0487, lalu hitung estimasi pencairannya jika persentase tanggungannya 80%. Jelaskan juga rute verifikasi tercepatnya menurut SOP."
    ),
    (
        "Skenario 2: Penanganan Galat (Self-Correction)",
        "Cek status klaim nomor 0487 dong."  # Sengaja format salah agar MCP mengembalikan error & agen memperbaikinya
    ),
    (
        "Skenario 3: Penolakan Aman (Out-of-Domain / Anti-Halusinasi)",
        "Bagaimana cara mengurus perpanjangan STNK kendaraan yang hilang dan berapa biaya pajaknya?"
    ),
]

async def main():
    with open("transkrip_uji_coba_m4.txt", "w", encoding="utf-8") as f:
        for judul, query in SKENARIO_UJI:
            header = f"\n{'='*60}\n{judul}\nQuery: {query}\n{'='*60}\n"
            print(header)
            f.write(header)

            hasil = await run_react_agent(query)
            for t in hasil["trace"]:
                print(t)
                f.write(t + "\n")

            footer = f"\n>>> JAWABAN AKHIR:\n{hasil['final_answer']}\n"
            print(footer)
            f.write(footer)

if __name__ == "__main__":
    asyncio.run(main())
