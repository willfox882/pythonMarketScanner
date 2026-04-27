#!/usr/bin/env bash
# tests/run_all_tests.sh — Run full pytest suite; exit nonzero on any failure.
# Usage: bash tests/run_all_tests.sh [pytest-args...]
#
# Acceptance gates:
#   - All tests must pass (pytest exit 0)
#   - Synthetic data acceptance checks run via test_monitoring_acceptance.py
#   - Integration tests run via test_integration_reports.py
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$REPO_ROOT"

echo "=========================================="
echo " Equity Scanner — Full Test Suite"
echo " Scoring version: 3.1.0"
echo " Working dir: $REPO_ROOT"
echo "=========================================="

# Run pytest with verbose output, show short traceback on failure
python -m pytest \
    tests/ \
    swing_pkg/tests/ \
    --tb=short \
    --strict-markers \
    -v \
    "$@"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo "✓ All tests passed (scoring_version 3.1.0)."
else
    echo ""
    echo "✗ Test suite FAILED (exit code $EXIT_CODE)."
fi

exit $EXIT_CODE
