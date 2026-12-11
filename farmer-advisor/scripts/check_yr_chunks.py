import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
from app.config import settings

def main():
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    col = client.get_collection("krishi_documents")
    res = col.get(where={"filename": "pp_rabi.pdf"}, include=["documents", "metadatas"])

    found_chunks = []
    for doc, meta in zip(res["documents"], res["metadatas"]):
        doc_lower = doc.lower()
        if "yellow" in doc_lower and "rust" in doc_lower:
            # check for dosage and water volume
            has_prod = any(p in doc_lower for p in ["taqat", "caviet", "nativo", "tilt", "buttermilk", "propiconazole", "tebuconazole"])
            has_dose = any(d in doc_lower for d in ["g ", "gm ", "ml ", "litres", "liters", "%"])
            has_water = "water" in doc_lower and any(w in doc_lower for w in ["200", "litres", "liters", "volume"])
            if has_prod and has_dose and has_water:
                found_chunks.append((doc, meta))

    print(f"Found {len(found_chunks)} yellow rust chunks with product, dose, unit, and water volume.\n")
    for i, (doc, meta) in enumerate(found_chunks[:3], 1):
        print(f"==================== CHUNK #{i} ====================")
        print(f"Chunk ID        : {meta.get('prev_chunk_id')} <- {meta.get('filename')} [idx: {meta.get('chunk_index')}] -> {meta.get('next_chunk_id')}")
        print(f"Source & Page   : [{meta.get('title')}, Page {meta.get('page_display')}]")
        print(f"Section Path    : {meta.get('section')}")
        print(f"Crop / Season   : {meta.get('crop')} / {meta.get('season')}")
        print("Content:")
        print(doc.strip())
        print("-" * 80 + "\n")

if __name__ == "__main__":
    main()
