import os
import sys
import argparse
from datetime import datetime, timezone

# T007-T020 integration imports
from swing_pkg.options_flow import compute_options_flow
from swing_pkg.earnings_engine import compute_expected_move
from swing_pkg.form4 import fetch_form4, _compute_score
from swing_pkg.short_squeeze import compute_squeeze
from swing_pkg.speculative_overlay import score as compute_speculative_score
from swing_pkg.macro_engine import regime_score
from swing_pkg.optimizer import recommend_sizes
from reports.deep_dive import generate_memo
from email_templates.report_email import render_daily_email

# Dummy configs for integration
import yaml

def load_config():
    with open("swing_pkg/config.yaml", "r") as f:
        return yaml.safe_load(f)

def run_once(use_fixtures=False, out_dir="reports/snapshots"):
    config = load_config()
    
    # Load tickers list (mock)
    tickers = ["AAPL", "MSFT"]
    
    now_iso = datetime.now(timezone.utc).isoformat()
    
    macro_inputs = {"yield_curve": 0.5, "vix": 15.0}
    weights = {"yield_curve": 0.5, "vix": -0.5}
    macro = regime_score(macro_inputs, weights)
    
    results = []
    
    # Iterate over tickers
    for ticker in tickers:
        import pandas as pd
        import json
        
        # Load mock data if fixtures used
        options_df = pd.DataFrame([{"volume": 1000, "open_interest": 500}])
        hist_options = pd.DataFrame([{"straddle_price": 5.0}])
        
        with open("fixtures/form4_sample.json", "r") as f:
            form4_json = json.load(f)
            
        metrics_dict = {"short_interest": 0.2, "borrow_rate": 0.05}
        
        options_out = compute_options_flow(ticker, options_df)
        earnings_out = compute_expected_move(150.0, 0.40, 5)
        
        # MOCK Form4 handling
        insider_score = _compute_score([])
        insider_out = {"score": insider_score}
        
        squeeze_out = compute_squeeze(20.0, 5.0, 10.0, options_out.get("options_flow_score", 0))
        
        # Speculative Score inputs
        spec_out = compute_speculative_score(
            ticker, 
            options_out.get("options_flow_score", 0), 
            insider_out.get("score", 0), 
            squeeze_out.squeeze_score, 
            earnings_out.get("move_pct", 0)
        )
        
        # Optimizer
        cov_matrix = {ticker: {ticker: 0.04}}
        adv_dict = {ticker: 1000000}
        sizes = recommend_sizes({"AAPL": 0.8, "MSFT": 0.6}, cov_matrix, adv_dict)
        
        result = {
            'ticker': ticker,
            'timestamp': now_iso,
            'price': 150.0,
            'scores': {
                'options_flow': options_out.get("options_flow_score", 0),
                'earnings': earnings_out.get("move_pct", 0),
                'insider': insider_out.get("score", 0),
                'squeeze': squeeze_out.squeeze_score,
                'speculative': spec_out.speculative_score
            },
            'macro_regime': macro,
            'drivers': {}
        }
        results.append(result)

    # Rank results by speculative_score
    results.sort(key=lambda x: x['scores']['speculative'], reverse=True)
    top_n = config.get("DEEP_DIVE_TOP_N", 10)
    top_results = results[:top_n]
    
    # Deep dive
    for res in top_results:
        t = res['ticker']
        memo_res = generate_memo(t, {"output_dir": out_dir, "smoothed_conviction": res['scores']['speculative']*100})
        res['deep_dive_path'] = memo_res.get('html_path')
        res['has_deep_dive'] = True

    # Email render
    email_html = render_daily_email(top_results, {"date": now_iso})
    
    email_outbox = config.get("EMAIL_OUTBOX_DIR", "outbox")
    os.makedirs(email_outbox, exist_ok=True)
    
    date_str = datetime.now().strftime("%Y%m%d")
    out_path = os.path.join(email_outbox, f"daily_brief_{date_str}.html")
    with open(out_path, "w") as f:
        f.write(email_html)
        
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-once", action="store_true")
    parser.add_argument("--use-fixtures", action="store_true")
    parser.add_argument("--out-dir", default="reports/snapshots")
    args = parser.parse_args()
    
    if args.run_once:
        run_once(args.use_fixtures, args.out_dir)

if __name__ == "__main__":
    main()
