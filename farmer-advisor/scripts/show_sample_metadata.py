import sys
from pathlib import Path
import random

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
from app.config import settings

def main():
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    col = client.get_collection("krishi_documents")
    
    # 5 wheat chunks
    wheat_res = col.get(where={"crop": "wheat"}, limit=100, include=["documents", "metadatas"])
    random.seed(42)
    wheat_indices = random.sample(range(len(wheat_res["ids"])), 5)
    
    print("=" * 80)
    print("5 RANDOM WHEAT CHUNKS (TOC & HEADING DERIVED METADATA)")
    print("=" * 80)
    for i, idx in enumerate(wheat_indices, 1):
        meta = wheat_res["metadatas"][idx]
        doc = wheat_res["documents"][idx]
        print(f"\n[WHEAT CHUNK #{i}] ID: {wheat_res['ids'][idx]}")
        print(f"  Source Document : {meta.get('title')}")
        print(f"  Page Number     : {meta.get('page_display')}")
        print(f"  Crop Tag        : {meta.get('crop')}")
        print(f"  Season Tag      : {meta.get('season')}")
        print(f"  Section Path    : {meta.get('section')}")
        print(f"  Prev/Next IDs   : {meta.get('prev_chunk_id')} -> {meta.get('next_chunk_id')}")
        print(f"  Snippet         : {repr(doc[:120].strip())}")

    # 5 non-wheat chunks
    all_res = col.get(limit=400, include=["documents", "metadatas"])
    non_wheat = [
        (all_res["ids"][i], all_res["documents"][i], all_res["metadatas"][i])
        for i in range(len(all_res["ids"]))
        if all_res["metadatas"][i].get("crop") not in ["wheat", None]
    ]
    non_wheat_indices = random.sample(range(len(non_wheat)), 5)
    
    print("\n" + "=" * 80)
    print("5 RANDOM NON-WHEAT CHUNKS (TOC & HEADING DERIVED METADATA)")
    print("=" * 80)
    for i, idx in enumerate(non_wheat_indices, 1):
        cid, doc, meta = non_wheat[idx]
        print(f"\n[NON-WHEAT CHUNK #{i}] ID: {cid}")
        print(f"  Source Document : {meta.get('title')}")
        print(f"  Page Number     : {meta.get('page_display')}")
        print(f"  Crop Tag        : {meta.get('crop')}")
        print(f"  Season Tag      : {meta.get('season')}")
        print(f"  Scheme Tag      : {meta.get('scheme')}")
        print(f"  Section Path    : {meta.get('section')}")
        print(f"  Prev/Next IDs   : {meta.get('prev_chunk_id')} -> {meta.get('next_chunk_id')}")
        print(f"  Snippet         : {repr(doc[:120].strip())}")

if __name__ == "__main__":
    main()
