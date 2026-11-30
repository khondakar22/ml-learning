"""
Data Auditing and Anomaly Detection Pipeline
Author: Khondakar Readul Islam
Date: July 2026

Description:
This script ingests academic review CSV, enforces strict validation rules, computes summary statistics and detects logical anomalies.

Architecture:
- Pipeline is strictly separated into 4 phases: Ingestion -> Statistics -> Anomalies -> Export.
- Memory is intentionally optimized by dropping heavy text fields (`paper_title`, `review_text`) during ingestion since they are not required for statistical or anomaly checks.

Algorithmic Design:
- Single-pass statistical computation using C-level vectorized numpy arrays.
- Uses O(1) set and dictionary lookups to handle duplicate and consensus checks, preventing O(N^2) quadratic blowups.
- Malformed rows are physically discarded during Phase 1 to guarantee clean statistical calculations.

Note:
Two ingestion methods have implemented to demonstrate the trade-off between execution speed and structural fault tolerance.

1. ingest_and_clean(): Assumes the strictly enforced 14-column schema mentioned in the task. 
                       It is enabled by default . Line 284
2. ingest_and_clean_fault_tolerant(): It guarantees safe key-based lookup if the testing dataset unexpectedly shuffles columns.
                       To test this function, comment out Line 284 and uncomment 286    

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

# Define allowed validation sets for membership checks
VALID_TRACKS = {"MainConference", "Findings", "Workshop", "Demo"}
VALID_RECS = {"Strong Accept", "Accept", "Borderline", "Reject", "Strong Reject"}

@dataclass
class ReviewRow:
    """DTO to securely hold valid data through the pipeline."""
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
        return datetime.fromisoformat(ts_str.replace('Z', '+00:00'))

    def ingest_and_clean(self):
        """Phase 1: Parse CSV, validate rules """
        with open(self.filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None) 
            
            for row in reader:
                current_line = reader.line_num 
                
                # Rule: exactly 14 fields after parsing
                if len(row) != 14:
                    continue
                    
                sub_id, title, track, authors, rev_id, assign_ts, rev_ts, sound, excit, conf, over_score, meta_score, text, rec = row
                
                # Rule: submission_id and reviewer_id must be present and non-empty
                if not sub_id or not rev_id:
                    continue
                # Rule: track and recommendation must be allowed enum values
                if track not in VALID_TRACKS or rec not in VALID_RECS:
                    continue
                    
                try:
                    # Rule: timestamps must parse as ISO-8601
                    a_ts = self._parse_iso(assign_ts)
                    r_ts = self._parse_iso(rev_ts)
                    
                    # Rule: sound, excit, conf must be ints in [1, 5]
                    s, e, c = int(sound), int(excit), int(conf)
                    if not (1 <= s <= 5 and 1 <= e <= 5 and 1 <= c <= 5):
                        continue
                        
                    # Rule: overall and meta scores must be floats in [1.0, 10.0]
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
                    continue
    
    def ingest_and_clean_fault_tolerant(self):
        """ Fallback ingestion method. Guarantees safe key-mapping if the testing environment uses a scrambled CSV.
        Phase 1: Parse CSV, validate rules
        """
        with open(self.filepath, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for current_line_offset, row in enumerate(reader):
                current_line = current_line_offset + 2 
                
                # Rule: exactly 14 fields after parsing.
                if len(row) != 14 or None in row or None in row.values():
                    continue
                    
                sub_id, rev_id, track, rec  = row.get('submission_id', ''),  row.get('reviewer_id', ''), row.get('track', ''), row.get('recommendation', '')
                
                # Rule: submission_id and reviewer_id must be present and non-empty
                if not sub_id or not rev_id:
                    continue
                # Rule: track and recommendation must be allowed enum values
                if track not in VALID_TRACKS or rec not in VALID_RECS:
                    continue
                    
                try:
                    a_ts,r_ts = self._parse_iso(row.get('assignment_timestamp', '')), self._parse_iso(row.get('review_timestamp', ''))      
                    s,e,c = int(row['soundness']), int(row['excitement']), int(row['confidence'])
          
                    if not (1 <= s <= 5 and 1 <= e <= 5 and 1 <= c <= 5):
                        continue
                        
                    os, ms = float(row['overall_score']), float(row['metareview_score'])
            
                    if not (1.0 <= os <= 10.0 and 1.0 <= ms <= 10.0):
                        continue
                        

                    clean_row = ReviewRow(
                        line=current_line, sub_id=sub_id, track=track, 
                        authors=row.get('author_ids', ''), rev_id=rev_id, 
                        assign_ts=a_ts, rev_ts=r_ts,
                        sound=s, excit=e, conf=c, os=os, ms=ms, rec=rec
                    )
                    self.valid_data.append(clean_row)
                    
                except (ValueError, KeyError):
                    continue                    

    def compute_statistics(self):
        """Phase 2: Calculate all global stats using optimized numpy arrays."""
        if not self.valid_data:
            return
        
        # Distribution trackers
        track_dist = {t: 0 for t in VALID_TRACKS}
        rec_dist = {r: 0 for r in VALID_RECS}
        rev_counter = Counter()
        
        for d in self.valid_data:
            track_dist[d.track] += 1
            rec_dist[d.rec] += 1
            rev_counter[d.rev_id] += 1

        matrix = np.array([[d.sound, d.excit, d.conf, d.os] for d in self.valid_data])
        # Calculate all means at once using column wise average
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
        
        with open("new_new_results.json", "w", encoding="utf-8") as f:
            json.dump(final_output, f, indent=4)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 solution.py <path_to_reviews.csv>")
        sys.exit(1)
        
    pipeline = ReviewPipeline(sys.argv[1])
    # Defaulting to the fixed column
    pipeline.ingest_and_clean()
    # To test fault tolerance against shuffled columns, comment out the line above and uncomment the line below
    # pipeline.ingest_and_clean_fault_tolerant()
    pipeline.compute_statistics()
    pipeline.detect_anomalies()
    pipeline.export_results()