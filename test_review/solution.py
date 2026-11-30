#!/usr/bin/env python3
"""Peer-review data wrangling: clean reviews.csv, compute stats, flag anomalies.

Usage: python3 solution.py reviews.csv   ->   writes results.json to cwd

Pipeline is three separate stages so each can be reasoned about independently:
  1. load_valid_rows  - parse + validate, keeping true physical line numbers
  2. compute_statistics - summary stats over valid rows only
  3. detect_anomalies - the seven rule checks over valid rows only
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

EXPECTED_FIELDS = 14

TRACKS = ["MainConference", "Findings", "Workshop", "Demo"]
RECOMMENDATIONS = ["Strong Accept", "Accept", "Borderline", "Reject", "Strong Reject"]

# Half-open bands per the spec; Strong Accept's upper bound is inclusive.
RECOMMENDATION_BANDS = {
    "Strong Reject": (1.0, 2.5),
    "Reject": (2.5, 5.0),
    "Borderline": (5.0, 6.0),
    "Accept": (6.0, 8.0),
    "Strong Accept": (8.0, 10.0),
}


def parse_iso8601(value):
    """Return a datetime for an ISO-8601 string, or None if it does not parse."""
    text = value.strip()
    if not text:
        return None
    # fromisoformat only learned to accept a trailing 'Z' in 3.11.
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def parse_int_in_range(value, low, high):
    """Strict int parse bounded to [low, high]. Rejects floats like '3.5'."""
    try:
        parsed = int(value.strip())
    except (ValueError, AttributeError):
        return None
    return parsed if low <= parsed <= high else None


def parse_float_in_range(value, low, high):
    try:
        parsed = float(value.strip())
    except (ValueError, AttributeError):
        return None
    if parsed != parsed:  # NaN never satisfies the range, but be explicit.
        return None
    return parsed if low <= parsed <= high else None


def load_valid_rows(path):
    """Parse the CSV and return only rows passing every validity check.

    Each returned record carries `line_number`, the 1-indexed physical line of
    the row's *first* line (header is line 1), which is what anomalies report.
    """
    valid = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)  # discard header
        except StopIteration:
            return valid

        # reader.line_num tracks physical lines consumed so far, so the line a
        # record *starts* on is whatever the previous record ended at, plus one.
        previous_line_num = 1
        for fields in reader:
            start_line = previous_line_num + 1
            previous_line_num = reader.line_num

            if len(fields) != EXPECTED_FIELDS:
                continue

            (submission_id, _title, track, author_ids, reviewer_id,
             assignment_ts, review_ts, soundness, excitement, confidence,
             overall_score, metareview_score, _text, recommendation) = fields

            submission_id = submission_id.strip()
            reviewer_id = reviewer_id.strip()
            if not submission_id or not reviewer_id:
                continue
            if track not in TRACKS or recommendation not in RECOMMENDATIONS:
                continue

            assigned_at = parse_iso8601(assignment_ts)
            reviewed_at = parse_iso8601(review_ts)
            if assigned_at is None or reviewed_at is None:
                continue

            soundness_v = parse_int_in_range(soundness, 1, 5)
            excitement_v = parse_int_in_range(excitement, 1, 5)
            confidence_v = parse_int_in_range(confidence, 1, 5)
            if None in (soundness_v, excitement_v, confidence_v):
                continue

            overall_v = parse_float_in_range(overall_score, 1.0, 10.0)
            metareview_v = parse_float_in_range(metareview_score, 1.0, 10.0)
            if overall_v is None or metareview_v is None:
                continue

            valid.append({
                "line_number": start_line,
                "submission_id": submission_id,
                "track": track,
                "author_ids": [a for a in author_ids.split("|") if a],
                "reviewer_id": reviewer_id,
                "assigned_at": assigned_at,
                "reviewed_at": reviewed_at,
                "soundness": soundness_v,
                "excitement": excitement_v,
                "confidence": confidence_v,
                "overall_score": overall_v,
                "metareview_score": metareview_v,
                "recommendation": recommendation,
            })
    return valid


def compute_statistics(rows):
    """Summary statistics over valid rows only."""
    overall = np.fromiter((r["overall_score"] for r in rows), dtype=float, count=len(rows))
    excitement = np.fromiter((r["excitement"] for r in rows), dtype=float, count=len(rows))
    soundness = np.fromiter((r["soundness"] for r in rows), dtype=float, count=len(rows))
    confidence = np.fromiter((r["confidence"] for r in rows), dtype=float, count=len(rows))

    track_counts = Counter(r["track"] for r in rows)
    recommendation_counts = Counter(r["recommendation"] for r in rows)
    reviewer_counts = Counter(r["reviewer_id"] for r in rows)

    # Pearson is undefined if either series has zero variance.
    if len(rows) > 1 and overall.std() > 0 and excitement.std() > 0:
        correlation = float(np.corrcoef(overall, excitement)[0, 1])
    else:
        correlation = 0.0

    return {
        "valid_review_count": len(rows),
        "papers_reviewed": len({r["submission_id"] for r in rows}),
        "top_reviewers": [[rid, count] for rid, count in reviewer_counts.most_common(3)],
        "track_distribution": {t: track_counts.get(t, 0) for t in TRACKS},
        "recommendation_distribution": {
            rec: recommendation_counts.get(rec, 0) for rec in RECOMMENDATIONS
        },
        "average_scores": {
            "soundness": round(float(soundness.mean()), 6),
            "excitement": round(float(excitement.mean()), 6),
            "confidence": round(float(confidence.mean()), 6),
            "overall_score": round(float(overall.mean()), 6),
        },
        "score_correlation_overall_vs_excitement": round(correlation, 6),
    }


def detect_anomalies(rows):
    """Run all seven checks. A row may yield several entries, one per type."""
    anomalies = []

    def flag(row, anomaly_type, reason):
        anomalies.append({
            "line_number": row["line_number"],
            "submission_id": row["submission_id"],
            "reviewer_id": row["reviewer_id"],
            "type": anomaly_type,
            "reason": reason,
        })

    # --- 1. score_outlier: population stddev (ddof=0) per the spec ---
    overall = np.fromiter((r["overall_score"] for r in rows), dtype=float, count=len(rows))
    outlier_threshold = float(overall.mean() + 3.0 * overall.std())

    # --- 3. metareview_inconsistency: consensus = mode of the paper's scores ---
    metareviews_by_submission = defaultdict(list)
    for row in rows:
        metareviews_by_submission[row["submission_id"]].append(row["metareview_score"])
    consensus = {}
    for submission_id, scores in metareviews_by_submission.items():
        if len(scores) >= 2:
            # Counter.most_common is insertion-ordered on ties, so the
            # first-seen value wins -- deterministic across runs.
            consensus[submission_id] = Counter(scores).most_common(1)[0][0]

    # --- 4. duplicate_review: single pass over (submission, reviewer) pairs ---
    seen_pairs = set()

    for row in rows:
        score = row["overall_score"]

        if score > outlier_threshold:
            flag(row, "score_outlier",
                 f"overall_score {score} exceeds mean+3sd threshold {outlier_threshold:.4f}")

        if row["reviewer_id"] in row["author_ids"]:
            flag(row, "coi_violation",
                 f"reviewer {row['reviewer_id']} is an author of {row['submission_id']}")

        expected = consensus.get(row["submission_id"])
        if expected is not None and row["metareview_score"] != expected:
            flag(row, "metareview_inconsistency",
                 f"metareview_score {row['metareview_score']} differs from consensus {expected}")

        pair = (row["submission_id"], row["reviewer_id"])
        if pair in seen_pairs:
            flag(row, "duplicate_review",
                 f"repeat review of {row['submission_id']} by {row['reviewer_id']}")
        else:
            seen_pairs.add(pair)

        low, high = RECOMMENDATION_BANDS[row["recommendation"]]
        # Every band is half-open except Strong Accept, which includes 10.0.
        in_band = low <= score < high or (row["recommendation"] == "Strong Accept" and score == high)
        if not in_band:
            flag(row, "recommendation_score_mismatch",
                 f"overall_score {score} outside [{low}, {high}) implied by '{row['recommendation']}'")

        conf = row["confidence"]
        if (conf <= 2 and (score < 3.0 or score > 8.0)) or (conf == 5 and 4.0 <= score <= 6.0):
            flag(row, "confidence_score_mismatch",
                 f"confidence {conf} inconsistent with overall_score {score}")

        if row["reviewed_at"] < row["assigned_at"]:
            flag(row, "review_before_assignment",
                 "review_timestamp precedes assignment_timestamp")

    return anomalies


def main():
    input_path = sys.argv[1] if len(sys.argv) > 1 else "reviews.csv"

    valid_rows = load_valid_rows(input_path)
    results = compute_statistics(valid_rows)
    results["anomalies"] = detect_anomalies(valid_rows)

    with open("a_results.json", "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print(f"Valid rows: {results['valid_review_count']}  "
          f"Anomalies: {len(results['anomalies'])}")


if __name__ == "__main__":
    main()
