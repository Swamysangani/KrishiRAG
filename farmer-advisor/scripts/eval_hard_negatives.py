import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.reranker import LocalCrossEncoderReranker

def main():
    reranker = LocalCrossEncoderReranker.get_instance()
    
    test_cases = [
        {
            "query": "yellow rust wheat control",
            "candidates": [
                ("Wheat Yellow Rust (Target: Page 27)", "Spray the crop with 300 g Taqat 75 WP or 120 g Nativo 75 WG or 200 mL Tilt 25 EC in 200 litres of water per acre as soon as yellow rust is noticed."),
                ("Paddy Blast / Sheath Blight (Hard Negative)", "For blast management in paddy, spray 200 mL Amistar Top or 200 g Tricyclazole 75 WP in 200 litres of water per acre."),
                ("Cotton Whitefly / Bollworm (Hard Negative)", "For whitefly on Bt cotton, spray 80 g Polo 50 WP (diafenthiuron) or 400 mL Pyriproxyfen 10 EC in 150 litres of water per acre."),
                ("Sugarcane Red Rot (Hard Negative)", "For control of red rot in sugarcane, treat seed sets with 0.25% Emisan in 100 litres of water before planting."),
            ]
        },
        {
            "query": "wheat sowing time Punjab",
            "candidates": [
                ("Wheat Sowing Time (Target: Page 13)", "First fortnight of November is the optimum sowing time of wheat crop. Long duration varieties can be commenced from fourth week of October."),
                ("Paddy Transplanting Dates (Hard Negative)", "Transplanting of PR 126 should be done from 20 June to 10 July. Basmati rice should be transplanted in July."),
                ("Sugarcane Autumn/Spring Planting (Hard Negative)", "Autumn sugarcane should be planted from mid-September to mid-October. Spring cane is planted in February-March."),
                ("Gram Sowing Time (Hard Negative)", "Sowing of desi gram under irrigated conditions should be completed from 25 October to 10 November."),
            ]
        },
        {
            "query": "PM-KISAN eligibility",
            "candidates": [
                ("PM-KISAN Guidelines (Hypothetical Target)", "All landholder farmer families having cultivable land in their names are eligible for income support under PM-KISAN scheme."),
                ("PM-KMY Pension Registration (Hard Negative)", "Under PM-KMY, small and marginal farmers aged 18 to 40 years can enrol for a monthly pension of Rs 3,000 after reaching 60 years."),
                ("PMFBY Insurance Cut-off Dates (Hard Negative)", "The cut-off date for enrolment under PMFBY for loanee and non-loanee farmers is 15th July for Kharif and 15th December for Rabi."),
                ("AIF Infrastructure Financing (Hard Negative)", "Under Agriculture Infrastructure Fund (AIF), loans up to Rs 2 crore are eligible for 3% interest subvention."),
            ]
        }
    ]

    print("=" * 95)
    print("CROSS-ENCODER RERANKER TABLE WITH HARD NEGATIVES (BAAI/bge-reranker-v2-m3)")
    print("=" * 95)
    
    for case in test_cases:
        q = case["query"]
        print(f"\nQUERY: '{q}'")
        print(f"{'Label / Type':<45} | {'Score':<10} | {'Status'}")
        print("-" * 95)
        
        cands = [{"content": text, "label": label} for label, text in case["candidates"]]
        reranked = reranker.rerank(query=q, candidates=cands, top_k=4)
        
        for r in reranked:
            is_target = "Target" in r["label"]
            status = "PASS (Top Target)" if (is_target and r["cross_score"] > 0.5) else ("PASS (Rejected Negative)" if not is_target and r["cross_score"] < 0.1 else "REVIEW")
            print(f"{r['label']:<45} | {r['cross_score']:<10.6f} | {status}")
            
    print("\n" + "=" * 95)

if __name__ == "__main__":
    main()
