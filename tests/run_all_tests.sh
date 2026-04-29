#!/usr/bin/env bash
set -e

echo "Running all tests..."
pytest -q tests/
