import json
import os
import re
from difflib import SequenceMatcher
import cactus

os.environ["CACTUS_TELEMETRY"] = "0"
mirage = cactus.Mirage()


def normalize_plate(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def run_benchmark():
    gt_path = "test_plates/ground_truth.json"
    if not os.path.exists(gt_path):
        print("Missing test_plates/ground_truth.json")
        return

    with open(gt_path, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    exact_matches = 0
    substring_matches = 0
    total = len(ground_truth)
    similarity_scores = []

    print(f"{'Image':<22} | {'Expected':<12} | {'Mirage OCR':<14} | {'Exact'} | {'Score'}")
    print("-" * 72)

    for filename, expected in ground_truth.items():
        filepath = os.path.join("test_plates", filename)
        if not os.path.exists(filepath):
            print(f"{filename:<22} | FILE NOT FOUND")
            continue

        res = mirage.describe(filepath, sections=["text"], fields=["bbox", "score"])
        items = sorted(
            res.get("text", []),
            key=lambda t: (
                round(t.get("bbox", [0, 0, 0, 0])[1] / 50),
                t.get("bbox", [0, 0, 0, 0])[0],
            ),
        )

        # Combine detected text regions in reading order (handles 2-line plates)
        regions_clean = [
            normalize_plate(t.get("string", "")) for t in items if t.get("string")
        ]
        combined_pred = "".join(regions_clean) or "NONE"
        avg_conf = (
            sum(t.get("score", 0.0) for t in items) / len(items) if items else 0.0
        )

        expected_norm = normalize_plate(expected)

        # Check if expected plate matches any single region or the combined two-line string
        is_exact = (expected_norm == combined_pred) or (expected_norm in regions_clean)
        is_contained = expected_norm in combined_pred

        if is_exact:
            exact_matches += 1
        if is_contained:
            substring_matches += 1

        # Best similarity across single regions or combined string
        candidates = regions_clean + [combined_pred]
        best_sim = max(
            SequenceMatcher(None, expected_norm, c).ratio() for c in candidates
        )
        similarity_scores.append(best_sim)

        print(
            f"{filename:<22} | {expected_norm:<12} | {combined_pred:<14} | {'PASS' if is_exact else 'FAIL':<5} | {avg_conf:.2f}"
        )

    print("-" * 72)
    print(f"Exact Match Accuracy:     {exact_matches}/{total} ({(exact_matches/total)*100:.1f}%)")
    print(f"Substring/Contained Rate: {substring_matches}/{total} ({(substring_matches/total)*100:.1f}%)")
    print(f"Avg Character Similarity: {(sum(similarity_scores)/total)*100:.1f}%")


if __name__ == "__main__":
    run_benchmark() 