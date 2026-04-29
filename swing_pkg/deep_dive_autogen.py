from typing import List, Dict, Any
from reports.deep_dive import generate_memo
import datetime

def generate_for_top(tickers: List[str], context: Dict[str, Any], out_dir: str) -> List[str]:
    generated_paths = []
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    for ticker in tickers:
        ticker_context = context.get(ticker, {})
        ticker_context["output_dir"] = out_dir
        ticker_context["run_id"] = run_id
        result = generate_memo(ticker, ticker_context)
        if "html_path" in result:
            generated_paths.append(result["html_path"])
    return generated_paths
