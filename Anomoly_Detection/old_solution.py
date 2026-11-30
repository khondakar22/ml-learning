"""
Review Data Auditing and Anomaly Detection Pipeline
Author: [Your Name]
Date: July 2026

Description:
This script ingests an academic review CSV, enforces strict validation rules, 
computes summary statistics, and detects logical anomalies. 

Architecture:
- Data is stored securely in a ReviewRow DTO.
- Uses O(1) set/dict lookups to prevent O(N^2) timeouts during duplication checks.
- Calculates global statistics using highly optimized numpy C-arrays.
- Discards malformed rows physically line-by-line prior to statistical calculation.
"""

import sys
import csv
import json
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import scipy.stats

# Define allowed validation sets for O(1) membership checks
VALID_TRACKS = {"MainConference", "Findings", "Workshop", "Demo"}
VALID_RECS = {"Strong Accept", "Accept", "Borderline", "Reject", "Strong Reject"}

@dataclass
class ReviewRow:
    """DTO to securely hold our valid data through the pipeline."""
    line: int
    sub_id: str
    track: str
    authors: str
    rev_id: str
    assign_ts: datetime
    rev_ts: datetime
    sound: int
    excit: int
    conf: int
    os: float
    ms: float
    rec: str


class ReviewPipeline:
    def __init__(self, filepath: str):
        target_path = Path(filepath).resolve()
        if not target_path.exists() or not target_path.is_file():
            print(f"Error: File not found at {target_path}")
            sys.exit(1)
            
        self.filepath = target_path
        self.valid_data = []
        self.anomalies = []
        self.stats = {}

    def _parse_iso(self, ts_str: str) -> datetime:
        # Fallback to handle trailing 'Z' if running on older Python 3 versions
        return datetime.fromisoformat(ts_str.replace('Z', '+00:00'))

    def ingest_and_clean(self):
        """Phase 1: Parse CSV, validate rules, and discard malformed rows."""
        with open(self.filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader) # Skip header
            
            for row in reader:
                # tracks exact physical line, even with embedded newlines
                current_line = reader.line_num 
                
                if len(row) != 14:
                    continue
                    
                sub_id, title, track, authors, rev_id, assign_ts, rev_ts, sound, excit, conf, over_score, meta_score, text, rec = row
                
                if not sub_id or not rev_id:
                    continue
                if track not in VALID_TRACKS or rec not in VALID_RECS:
                    continue
                    
                try:
                    a_ts = self._parse_iso(assign_ts)
                    r_ts = self._parse_iso(rev_ts)
                    
                    s, e, c = int(sound), int(excit), int(conf)
                    if not (1 <= s <= 5 and 1 <= e <= 5 and 1 <= c <= 5):
                        continue
                        
                    os, ms = float(over_score), float(meta_score)
                    if not (1.0 <= os <= 10.0 and 1.0 <= ms <= 10.0):
                        continue
                        
                    clean_row = ReviewRow(
                        line=current_line, sub_id=sub_id, track=track, authors=authors,
                        rev_id=rev_id, assign_ts=a_ts, rev_ts=r_ts,
                        sound=s, excit=e, conf=c, os=os, ms=ms, rec=rec
                    )
                    self.valid_data.append(clean_row)
                    
                except ValueError:
                    # Catch failing date parses or type casts
                    continue

    def compute_statistics(self):
        """Phase 2: Calculate all global stats using optimized numpy arrays."""
        if not self.valid_data:
            return

        track_dist = {t: 0 for t in VALID_TRACKS}
        rec_dist = {r: 0 for r in VALID_RECS}
        rev_counter = Counter()
        
        for d in self.valid_data:
            track_dist[d.track] += 1
            rec_dist[d.rec] += 1
            rev_counter[d.rev_id] += 1

        # Convert necessary fields directly into a highly optimized Numpy C-array
        # Columns: [soundness, excitement, confidence, overall_score]
        matrix = np.array([[d.sound, d.excit, d.conf, d.os] for d in self.valid_data])
        
        # Calculate all means at once using axis=0 (column-wise average)
        means = np.mean(matrix, axis=0)
        
        corr, _ = scipy.stats.pearsonr(matrix[:, 3], matrix[:, 1])
        
        self.stats = {
            "valid_review_count": len(self.valid_data),
            "papers_reviewed": len(set(d.sub_id for d in self.valid_data)),
            "top_reviewers": [[k, v] for k, v in rev_counter.most_common(3)],
            "track_distribution": track_dist,
            "recommendation_distribution": rec_dist,
            "average_scores": {
                "soundness": round(float(means[0]), 3),
                "excitement": round(float(means[1]), 3),
                "confidence": round(float(means[2]), 3),
                "overall_score": round(float(means[3]), 3)
            },
            "score_correlation_overall_vs_excitement": round(float(corr), 3)
        }
        
        # Save these properties for anomaly Phase 3
        self.mean_os = means[3]
        self.std_os = np.std(matrix[:, 3], ddof=0)
        
    def detect_anomalies(self):
        """Phase 3: Single O(N) pass to flag violations."""
        if not self.valid_data:
            return

        paper_metas = defaultdict(list)
        for d in self.valid_data:
            paper_metas[d.sub_id].append(d.ms)
            
        consensus = {}
        for pid, scores in paper_metas.items():
            consensus[pid] = Counter(scores).most_common(1)[0][0]

        seen_pairs = set()

        def flag(row: ReviewRow, anomaly_type: str, reason: str):
            self.anomalies.append({
                "line_number": row.line,
                "submission_id": row.sub_id,
                "reviewer_id": row.rev_id,
                "type": anomaly_type,
                "reason": reason
            })

        for d in self.valid_data:
            # 1. score_outlier
            if d.os > (self.mean_os + 3 * self.std_os):
                flag(d, "score_outlier", "overall_score exceeds mean + 3*stddev")
                
            # 2. coi_violation
            if d.rev_id in d.authors.split('|'):
                flag(d, "coi_violation", "Reviewer ID found in author list")
                
            # 3. metareview_inconsistency
            if len(paper_metas[d.sub_id]) > 1 and d.ms != consensus[d.sub_id]:
                flag(d, "metareview_inconsistency", "Does not match paper mode consensus")
                
            # 4. duplicate_review
            if (d.sub_id, d.rev_id) in seen_pairs:
                flag(d, "duplicate_review", "This submission/reviewer pair was already seen")
            else:
                seen_pairs.add((d.sub_id, d.rev_id))
                
            # 5. recommendation_score_mismatch
            mismatch = False
            if d.rec == "Strong Reject" and not (1.0 <= d.os < 2.5): mismatch = True
            elif d.rec == "Reject" and not (2.5 <= d.os < 5.0): mismatch = True
            elif d.rec == "Borderline" and not (5.0 <= d.os < 6.0): mismatch = True
            elif d.rec == "Accept" and not (6.0 <= d.os < 8.0): mismatch = True
            elif d.rec == "Strong Accept" and not (8.0 <= d.os <= 10.0): mismatch = True
            
            if mismatch:
                flag(d, "recommendation_score_mismatch", "Score lies outside recommendation band")
                
            # 6. confidence_score_mismatch
            if d.conf <= 2 and (d.os < 3.0 or d.os > 8.0):
                flag(d, "confidence_score_mismatch", "Extreme score given with low confidence")
            elif d.conf == 5 and (4.0 <= d.os <= 6.0):
                flag(d, "confidence_score_mismatch", "Middling score given with maximum confidence")
                
            # 7. review_before_assignment
            if d.rev_ts < d.assign_ts:
                flag(d, "review_before_assignment", "Review submitted chronologically prior to assignment")

    def export_results(self):
        """Phase 4: Merge state and write exactly to results.json schema."""
        final_output = self.stats.copy()
        final_output["anomalies"] = self.anomalies
        
        with open("results.json", "w", encoding="utf-8") as f:
            json.dump(final_output, f, indent=4)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 solution.py <path_to_reviews.csv>")
        sys.exit(1)
        
    pipeline = ReviewPipeline(sys.argv[1])
    pipeline.ingest_and_clean()
    pipeline.compute_statistics()
    pipeline.detect_anomalies()
    pipeline.export_results()