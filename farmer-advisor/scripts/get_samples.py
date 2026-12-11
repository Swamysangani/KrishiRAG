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
    res = col.get(where={"filename": "pp_rabi.pdf"}, limit=3, include=["documents", "metadatas"])
    for i in range(len(res["ids"])):
        meta = res["metadatas"][i]
        doc = res["documents"][i]
        print(f"=== SAMPLE CHUNK {i+1} ===")
        print(f"Document Title: {meta.get('title')}")
        print(f"File Name: {meta.get('filename')}")
        print(f"Page Number: {meta.get('page_number')}")
        print(f"Publisher: {meta.get('publisher')} (Edition: {meta.get('edition_year')})")
        print(f"Crop Tag: {meta.get('crop')}")
        print(f"Content:\n{doc.strip()}\n" + "-"*60)

if __name__ == "__main__":
    main()
