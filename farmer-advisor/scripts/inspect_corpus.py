import sys
from pathlib import Path
import fitz

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
from app.config import settings

def main():
    raw_dir = settings.raw_data_dir
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    col = client.get_collection("krishi_documents")
    
    print("=" * 80)
    print("CORPUS EXTRACTION & PAGE HEALTH AUDIT")
    print("=" * 80)
    
    pdf_files = sorted(list(raw_dir.glob("*.pdf")))
    total_all_chunks = 0
    
    for pdf in pdf_files:
        doc = fitz.open(pdf)
        num_pages = len(doc)
        zero_pages = []
        low_pages = []
        
        for pno in range(num_pages):
            text = doc[pno].get_text("text").strip()
            if len(text) == 0:
                zero_pages.append(pno + 1)
            elif len(text) < 60:
                low_pages.append((pno + 1, len(text), text[:30].replace("\n", " ")))
        
        doc.close()
        
        # Count chunks in Chroma
        res = col.get(where={"filename": pdf.name})
        chunk_count = len(res["ids"])
        total_all_chunks += chunk_count
        
        print(f"\nFile: {pdf.name}")
        print(f"  Total Pages  : {num_pages}")
        print(f"  Total Chunks : {chunk_count}")
        if zero_pages:
            print(f"  [ZERO TEXT] ({len(zero_pages)} pages): {zero_pages}")
        else:
            print("  [ZERO TEXT] None")
        if low_pages:
            print(f"  [LITTLE TEXT <60 chars] ({len(low_pages)} pages):")
            for lp, lsize, preview in low_pages[:10]:
                print(f"    - Page {lp}: {lsize} chars ({repr(preview)})")
            if len(low_pages) > 10:
                print(f"    ... and {len(low_pages) - 10} more pages")
        else:
            print("  [LITTLE TEXT] None")
            
    print("\n" + "=" * 80)
    print(f"TOTAL CHUNKS IN VECTOR STORE & BM25: {total_all_chunks}")
    print("=" * 80)

if __name__ == "__main__":
    main()
