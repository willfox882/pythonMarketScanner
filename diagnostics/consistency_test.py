"""
consistency_test.py — Multi-pass identity verification to detect non-determinism.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Any

import yaml

from swing_pkg.main import run as run_pipeline
from diagnostics.scoring_audit import run_full_audit

log = logging.getLogger(__name__)

def compare_results(res1: Dict[str, Any], res2: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two audit results and return a diff map."""
    diffs = {}
    
    # We only compare the tickers present in both
    common_tickers = set(res1.keys()).intersection(set(res2.keys()))
    
    for t in common_tickers:
        t_diffs = []
        a1 = res1[t]
        a2 = res2[t]
        
        # Compare key fields
        fields_to_compare = [
            ("conviction", "raw"),
            ("conviction", "smoothed"),
            ("conviction", "alpha_used"),
            ("component_vector", "technical"),
            ("component_vector", "fundamental"),
            ("component_vector", "risk_penalty"),
        ]
        
        for section, field in fields_to_compare:
            v1 = a1.get(section, {}).get(field)
            v2 = a2.get(section, {}).get(field)
            if v1 != v2:
                t_diffs.append({
                    "path": f"{section}.{field}",
                    "val1": v1,
                    "val2": v2
                })
        
        # Compare fundamental sub-scores
        s1 = a1.get("fundamental_audit", {}).get("sub_scores", {})
        s2 = a2.get("fundamental_audit", {}).get("sub_scores", {})
        for k in set(s1.keys()).union(s2.keys()):
            if s1.get(k) != s2.get(k):
                t_diffs.append({
                    "path": f"fundamental_audit.sub_scores.{k}",
                    "val1": s1.get(k),
                    "val2": s2.get(k)
                })

        if t_diffs:
            diffs[t] = t_diffs
            
    return diffs

def run_two_pass_check(tickers: list[str] = None):
    """
    Run the full scoring pipeline twice in the same process
    Compare top-10 tickers, raw/smoothed conviction, component vectors.
    """
    if tickers is None:
        # Load from config universe if none provided
        config_path = Path(__file__).resolve().parent.parent / "swing_pkg" / "config.yaml"
        with config_path.open("r") as f:
            cfg = yaml.safe_load(f)
        tickers = cfg["universe"][:10]  # Check first 10 for speed

    print(f"Starting Two-Pass Consistency Check for {len(tickers)} tickers...")
    
    # Pass 1
    print("Pass 1...")
    res1 = run_full_audit(tickers)
    
    # Pass 2
    print("Pass 2...")
    res2 = run_full_audit(tickers)
    
    diffs = compare_results(res1, res2)
    
    if diffs:
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        diff_path = log_dir / "consistency_diff.json"
        with diff_path.open("w") as f:
            json.dump(diffs, f, indent=2)
        
        print(f"!!! CONSISTENCY FAILURE !!! Diffs written to {diff_path}")
        raise AssertionError(f"Non-deterministic results detected for {list(diffs.keys())}")
    else:
        print("Success: Results are identical between passes.")

if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else None
    run_two_pass_check(targets)
