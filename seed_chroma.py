"""
Skrip seeding Vector Knowledge Base ChromaDB untuk Milestone 4.
Menggunakan data korpus SOP klaim asuransi kesehatan Allianz dari Milestone 3
dengan metrik jarak cosine agar selaras dengan filter OOD di agent_core.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parent
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
EMBEDDINGS_FILE = PROJECT_ROOT / "data" / "embeddings" / "embeddings.jsonl"
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"

COLLECTION_NAME = "knowledge_base_klaim_asuransi"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Membaca seluruh baris JSON valid dari file JSONL."""
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    with path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if not records:
        raise ValueError(f"File kosong: {path}")
    return records


def load_records(recompute: bool = False) -> list[dict[str, Any]]:
    """
    Memuat chunk SOP beserta vektor embedding-nya.
    Memprioritaskan embeddings.jsonl hasil Milestone 3; jika belum ada atau
    recompute=True, menghitung embedding ulang dari chunks.jsonl.
    """
    if not recompute and EMBEDDINGS_FILE.exists():
        records = _load_jsonl(EMBEDDINGS_FILE)
        for rec in records:
            for req in ("chunk_id", "document_id", "source", "chunk_index", "text", "embedding"):
                if req not in rec:
                    raise ValueError(f"Field '{req}' tidak ditemukan pada {rec.get('chunk_id', 'unknown')}")
        return records

    chunks = _load_jsonl(CHUNKS_FILE)
    from sentence_transformers import SentenceTransformer

    print(f"Menghitung embedding dari {CHUNKS_FILE} menggunakan {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    for chunk, vec in zip(chunks, vectors):
        chunk["embedding"] = vec.tolist()
    return chunks


def seed_chroma(recompute: bool = False) -> int:
    """Mengisi atau memperbarui koleksi ChromaDB secara idempoten dengan metrik cosine."""
    records = load_records(recompute=recompute)

    ids = [r["chunk_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Ditemukan chunk_id duplikat pada data sumber.")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Pastikan koleksi memakai cosine distance agar 1 - distance = cosine similarity
    existing_names = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing_names:
        existing = client.get_collection(name=COLLECTION_NAME)
        if (existing.metadata or {}).get("hnsw:space") != "cosine":
            client.delete_collection(name=COLLECTION_NAME)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    old_count = collection.count()
    if old_count > 0:
        old_ids = collection.get(limit=old_count)["ids"]
        if old_ids:
            collection.delete(ids=old_ids)

    documents = [r["text"] for r in records]
    embeddings = [r["embedding"] for r in records]
    metadatas = [
        {
            "document_id": r["document_id"],
            "source": r["source"],
            "chunk_index": int(r["chunk_index"]),
            "section": r.get("section", "Tidak diketahui"),
        }
        for r in records
    ]

    batch_size = 100
    for start in range(0, len(records), batch_size):
        end = min(start + batch_size, len(records))
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    final_count = collection.count()
    if final_count != len(records):
        raise RuntimeError(f"Jumlah dokumen ChromaDB ({final_count}) tidak sesuai sumber ({len(records)}).")

    print(f"Berhasil mengisi ChromaDB '{COLLECTION_NAME}' di {CHROMA_DIR}")
    print(f"Total chunk tersimpan: {final_count} (data lama dihapus: {old_count})")
    return final_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed ChromaDB untuk Allianz Claim AI Milestone 4.")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Hitung ulang embedding dari chunks.jsonl alih-alih memakai embeddings.jsonl.",
    )
    cli_args = parser.parse_args()
    seed_chroma(recompute=cli_args.recompute)
