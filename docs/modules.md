# Modules API Reference

- `macro_engine.regime_score(inputs: Dict[str,float], weights: Dict[str,float]) -> float`
- `deep_dive.generate_memo(ticker: str, context: Dict) -> Dict[str,Any]`
- `deep_dive_autogen.generate_for_top(tickers: List[str], context: Dict, out_dir: str) -> List[str]`
- `report_email.render_daily_email(results: List[Dict], template_vars: Dict) -> str`
- `report_viewer.open_report(path: str) -> bool`
- `monitoring_ic.compute_rolling_ic(factor_series: pd.Series, forward_returns: pd.Series, window: int) -> float`
- `execution_model.simulate_fill(order_size: float, adv: float, volatility: float) -> Dict[str,float]`
- `paperback.harness.run_scenario(name: str, tickers: List[str], start: date, end: date, seed: int) -> Dict`
- `reports.attribution.attribute_pnl(trades: List[Dict], factors: Dict) -> Dict`
- `data_parity.compute_field_quality(field_values: Dict[str,Any]) -> float`
- `dashboard.ticker_card.render_ticker_card(ticker_data: Dict) -> Dict`

## Config Keys
- USE_LLM
- DEEP_DIVE_TOP_N
- REPORT_OUT_DIR
- EMAIL_OUTBOX_DIR
- ACCEPTANCE_IC_THRESHOLD

## Fixtures Location
Fixtures live in the `fixtures/` directory.
