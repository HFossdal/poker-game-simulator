.PHONY: install test play match tournament analyze demo clean

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=holdem --cov-report=term-missing

play:
	python scripts/play_cli.py

match:
	python scripts/run_match.py

tournament:
	python scripts/run_tournament.py

analyze:
	python scripts/analyze_results.py

demo:
	python scripts/demo_hand_history.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
