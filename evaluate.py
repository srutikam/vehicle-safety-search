import argparse
import json
import os
import numpy as np

from data_loader import load_all_complaints
from preprocessing import preprocess_complaints
from search_engine import ComplaintSearchEngine

# Test queries to be used to evaluate BM25 and TF-IDF
QUERIES = [
    "Frame broke",
    "Engine cylinders misfiring",
    "headlights won't turn on"
]

# Location where retrieval results will be stored
QRELS_PATH = "eval/qrels.json"

# Convert search results into an organized record with rel=0
def format_search_results(results, top_k):
    if results is None or results.empty:
        return []

    items = []
    rank = 1
    for index, row in results.iterrows():
        vehicle = f"{row['YEARTXT']} {row['MAKETXT']} {row['MODELTXT']}".strip()
        entry = {
            "rank": rank,
            "odino": str(row["ODINO"]).strip(),
            "score": float(row["score"]),
            "rel": 0,
            "vehicle": vehicle,
            "component": row["COMPDESC"],
            "description": row["CDESCR"].strip(),
        }
        items.append(entry)
        rank += 1

    return items

# Run queries on both models and write results to QRELS_PATH for manual labeling
def generate_results(engine, queries, top_k):
    os.makedirs(os.path.dirname(QRELS_PATH), exist_ok=True)
    results = []

    for idx, query in enumerate(queries):
        qid = f"q{idx}"
        bm25 = engine.search_bm25(query, top_k=top_k)
        tfidf = engine.search_tfidf(query, top_k=top_k)

        entry = {
            "qid": qid,
            "query": query,
            "bm25": format_search_results(bm25, top_k),
            "tfidf": format_search_results(tfidf, top_k),
        }
        results.append(entry)

    with open(QRELS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved BM25 and TF-IDF results to {QRELS_PATH}")
    print('Modify results by setting "rel": 1 for relevant complaints, then rerun evaluate.py with --score.')

# Load complaint IDs and manually labeled relevance scores for a given algorithm
def load_data(path, algo):
    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)

    odinos = {}
    manual_labels = {}

    for entry in results:
        qid = entry["qid"]
        if algo in entry and entry[algo] is not None:
            algo_items = entry[algo]
        else:
            algo_items = []

        ids = []
        labels = {}

        for item in algo_items:
            odino = str(item["odino"]).strip()
            rel = int(item["rel"])
            ids.append(odino)
            labels[odino] = rel

        odinos[qid] = ids
        manual_labels[qid] = labels

    return odinos, manual_labels

# compute precision
def compute_precision(results, qrels, k):
    scores = []

    for qid, doc_ids in results.items():
        if qid not in qrels:
            continue

        relevant_count = 0

        for doc_id in doc_ids[:k]:
            if qrels[qid].get(doc_id, 0) > 0:
                relevant_count += 1

        scores.append(relevant_count / k)

    if not scores:
        return 0.0

    return np.mean(scores)

# compute NDCG
def compute_ndcg(results, qrels, k):
    def dcg(relevances):
        dcg_simple = sum(rel / np.log2(i + 2) for i, rel in enumerate(relevances[:k]))
        return dcg_simple

    ndcg_scores = []
    for qid, doc_ids in results.items():
        if qid not in qrels:
            continue
        relevances_current = [qrels[qid].get(doc_id, 0) for doc_id in doc_ids]
        idcg = dcg(sorted(qrels[qid].values(), reverse=True))
        if idcg == 0:
            continue
        ndcg_scores.append(dcg(relevances_current) / idcg)

    if not ndcg_scores:
        return 0.0
    return np.mean(ndcg_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10, help="K value for Precision@K and NDCG@K")
    parser.add_argument("--score", action="store_true", help="Read manual labels and compute scores")
    args = parser.parse_args()

    if not args.score:
        complaints = preprocess_complaints(load_all_complaints())
        engine = ComplaintSearchEngine(complaints)
        generate_results(engine, QUERIES, args.k)
    else:
        for algo in ["bm25", "tfidf"]:
            qid_odinos, manual_labels = load_data(QRELS_PATH, algo)
            precision = compute_precision(qid_odinos, manual_labels, args.k)
            ndcg = compute_ndcg(qid_odinos, manual_labels, args.k)
            print(f"{algo.upper()} Precision@{args.k}: {precision:.5f}")
            print(f"{algo.upper()} NDCG@{args.k}: {ndcg:.5f}")

    return


if __name__ == "__main__":
    main()
