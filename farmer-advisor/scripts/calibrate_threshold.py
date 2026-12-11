import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.hybrid import HybridRetriever, tokenize_multilingual, filter_substantive_tokens

IN_DOMAIN_QUERIES = [
    # English (5)
    ("EN", "yellow rust wheat control"),
    ("EN", "wheat sowing time Punjab"),
    ("EN", "recommended fertilizer dose for wheat"),
    ("EN", "PMFBY crop insurance claims process"),
    ("EN", "management of aphids in mustard"),
    # Hindi (5)
    ("HI", "गेहूं में पीला रतुआ की रोकथाम कैसे करें"),
    ("HI", "पंजाब में गेहूं की बुवाई का सही समय"),
    ("HI", "सरसों में चेपा कीट का नियंत्रण"),
    ("HI", "प्रधानमंत्री फसल बीमा योजना के नियम"),
    ("HI", "गेहूं में यूरिया और डीएपी कितनी डालें"),
    # Punjabi (5)
    ("PA", "ਕਣਕ ਵਿੱਚ ਪੀਲੀ ਕੁੰਗੀ ਦੀ ਰੋਕਥਾਮ"),
    ("PA", "ਪੰਜਾਬ ਵਿੱਚ ਕਣਕ ਬੀਜਣ ਦਾ ਸਹੀ ਸਮਾਂ"),
    ("PA", "ਸਰ੍ਹੋਂ ਦੇ ਕੀੜੇ ਅਤੇ ਬਿਮਾਰੀਆਂ"),
    ("PA", "ਕਣਕ ਵਿੱਚ ਖਾਦਾਂ ਦੀ ਵਰਤੋਂ"),
    ("PA", "ਫਸਲ ਬੀਮਾ ਯੋਜਨਾ ਦਾ ਦਾਅਵਾ ਕਿਵੇਂ ਕਰੀਏ"),
]

OFF_TOPIC_QUERIES = [
    # English (5)
    ("EN", "how to book train ticket on IRCTC"),
    ("EN", "best camera smartphone under 20000"),
    ("EN", "IPL cricket match schedule today"),
    ("EN", "recipe for making chocolate cake"),
    ("EN", "how to apply for passport online"),
    # Hindi (5)
    ("HI", "क्रिकेट वर्ल्ड कप किसने जीता"),
    ("HI", "दिल्ली से मुंबई की राजधानी ट्रेन टिकट"),
    ("HI", "मूवी डाउनलोड करने की वेबसाइट"),
    ("HI", "आधार कार्ड में मोबाइल नंबर कैसे बदलें"),
    ("HI", "घर पर पिज्जा कैसे बनाएं"),
    # Punjabi (5)
    ("PA", "ਚੰਡੀਗੜ੍ਹ ਤੋਂ ਅੰਮ੍ਰਿਤਸਰ ਬੱਸ ਦਾ ਸਮਾਂ"),
    ("PA", "ਨਵੇਂ ਪੰਜਾਬੀ ਗਾਣੇ ਡਾਊਨਲੋਡ ਕਰੋ"),
    ("PA", "ਕੈਨੇਡਾ ਦਾ ਸਟੱਡੀ ਵੀਜ਼ਾ ਕਿਵੇਂ ਲਈਏ"),
    ("PA", "ਸੋਨੇ ਦਾ ਅੱਜ ਦਾ ਭਾਅ ਕੀ ਹੈ"),
    ("PA", "ਲੁਧਿਆਣਾ ਵਿੱਚ ਵਧੀਆ ਕੱਪੜਿਆਂ ਦੀ ਦੁਕਾਨ"),
]


def run_calibration():
    retriever = HybridRetriever(enable_reranker=False)
    
    print("=" * 95)
    print("CALIBRATION EXPERIMENT: MIN_DENSE_SIMILARITY & BM25 MATCHES")
    print("=" * 95)
    print(f"{'Category':<12} | {'Lang':<4} | {'Max Cosine Sim':<14} | {'BM25 Score':<10} | {'Query'}")
    print("-" * 95)

    in_domain_sims = []
    in_domain_bm25 = []
    for lang, q in IN_DOMAIN_QUERIES:
        dense_hits = retriever.search_dense(q, top_k=1)
        sim = 1.0 - dense_hits[0]["dense_distance"] if dense_hits else 0.0
        in_domain_sims.append(sim)

        # BM25 substantive score
        tokens = tokenize_multilingual(q)
        sub_tokens = filter_substantive_tokens(tokens)
        scores = retriever.bm25.get_scores(sub_tokens) if (retriever.bm25 and sub_tokens) else [0.0]
        max_bm25 = float(max(scores)) if len(scores) > 0 else 0.0
        in_domain_bm25.append(max_bm25)

        print(f"{'IN-DOMAIN':<12} | {lang:<4} | {sim:<14.4f} | {max_bm25:<10.2f} | {q}")

    print("-" * 95)

    off_topic_sims = []
    off_topic_bm25 = []
    for lang, q in OFF_TOPIC_QUERIES:
        dense_hits = retriever.search_dense(q, top_k=1)
        sim = 1.0 - dense_hits[0]["dense_distance"] if dense_hits else 0.0
        off_topic_sims.append(sim)

        tokens = tokenize_multilingual(q)
        sub_tokens = filter_substantive_tokens(tokens)
        scores = retriever.bm25.get_scores(sub_tokens) if (retriever.bm25 and sub_tokens) else [0.0]
        max_bm25 = float(max(scores)) if len(scores) > 0 else 0.0
        off_topic_bm25.append(max_bm25)

        print(f"{'OFF-TOPIC':<12} | {lang:<4} | {sim:<14.4f} | {max_bm25:<10.2f} | {q}")

    print("=" * 95)
    print("\nSTATISTICAL SUMMARY:")
    print(f"  In-Domain Cosine Similarity  : Min = {min(in_domain_sims):.4f}, Max = {max(in_domain_sims):.4f}, Mean = {np.mean(in_domain_sims):.4f}")
    print(f"  Off-Topic Cosine Similarity  : Min = {min(off_topic_sims):.4f}, Max = {max(off_topic_sims):.4f}, Mean = {np.mean(off_topic_sims):.4f}")
    print(f"  In-Domain Max BM25 Score     : Min = {min(in_domain_bm25):.2f}, Max = {max(in_domain_bm25):.2f}, Mean = {np.mean(in_domain_bm25):.2f}")
    print(f"  Off-Topic Max BM25 Score     : Min = {min(off_topic_bm25):.2f}, Max = {max(off_topic_bm25):.2f}, Mean = {np.mean(off_topic_bm25):.2f}")

    recommended_threshold = round(float(np.mean([min(in_domain_sims), max(off_topic_sims)])), 4)
    gap = min(in_domain_sims) - max(off_topic_sims)
    print(f"\n  Separation Gap               : {gap:.4f}")
    print(f"  Calibrated min_dense_sim     : {recommended_threshold:.4f}")
    print("=" * 95)


if __name__ == "__main__":
    run_calibration()
