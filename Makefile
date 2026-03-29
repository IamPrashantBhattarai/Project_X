# =============================================================================
# DriftGuard — Makefile
# =============================================================================
# KEY CONCEPT: WHY A MAKEFILE IN ML PROJECTS?
# -----------------------------------------------
# A Makefile is a "muscle memory" interface for the project.
# Instead of memorizing 10 different commands, anyone can run:
#   make setup      → installs everything
#   make mlflow     → starts MLflow server
#   make test       → runs test suite
#   make lint       → checks code quality
#
# This is also what CI/CD pipelines call — your GitHub Actions workflow
# can run `make test` instead of duplicating the full command.

.PHONY: setup install mlflow mlflow-stop test lint type-check \
        preprocess split train clean help

# ── Setup ──────────────────────────────────────────────────────────────────────
setup: install
	pre-commit install
	@echo "✓ Pre-commit hooks installed"
	@echo "✓ DriftGuard dev environment ready"

install:
	pip install -e ".[dev]" || pip install -r requirements.txt
	@echo "✓ Dependencies installed"

# ── MLflow ─────────────────────────────────────────────────────────────────────
mlflow:
	@echo "Starting MLflow tracking server..."
	docker-compose up -d mlflow
	@echo "✓ MLflow UI: http://localhost:5000"

mlflow-stop:
	docker-compose stop mlflow

mlflow-logs:
	docker-compose logs -f mlflow

# ── Data Pipeline ──────────────────────────────────────────────────────────────
preprocess:
	@echo "Running preprocessing pipeline..."
	python scripts/run_preprocessing.py

split:
	@echo "Creating train/val/test/reference splits..."
	python scripts/run_split.py

# ── Testing ────────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short --cov=src --cov-report=term-missing

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

# ── Code Quality ───────────────────────────────────────────────────────────────
lint:
	ruff check src/ tests/ scripts/
	ruff format --check src/ tests/ scripts/

lint-fix:
	ruff check --fix src/ tests/ scripts/
	ruff format src/ tests/ scripts/

type-check:
	mypy src/

# ── Training (Phase 2) ─────────────────────────────────────────────────────────
train:
	python scripts/run_training.py

# ── Cleanup ────────────────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache/ .mypy_cache/ .ruff_cache/ htmlcov/ .coverage

# ── Help ───────────────────────────────────────────────────────────────────────
help:
	@echo "DriftGuard — Available commands:"
	@echo "  make setup         Install deps + pre-commit hooks"
	@echo "  make mlflow        Start MLflow tracking server (Docker)"
	@echo "  make preprocess    Run log parsing + normalization"
	@echo "  make split         Create train/val/test/reference splits"
	@echo "  make train         Fine-tune DistilBERT (Phase 2)"
	@echo "  make test          Run full test suite with coverage"
	@echo "  make lint          Check code quality (ruff)"
	@echo "  make lint-fix      Auto-fix linting issues"
	@echo "  make type-check    Run mypy static type checker"
	@echo "  make clean         Remove cache files"
