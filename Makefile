PYTHON ?= python3
CARGO  ?= cargo

.PHONY: all build build-release test test-py test-rs check clean help

all: check test

help:
	@echo "Kalshi Monolith (Rust TUI + Python Trading Engine)"
	@echo "  make build          Build Rust kalshi-tui (debug)"
	@echo "  make build-release  Build Rust kalshi-tui (release)"
	@echo "  make test           Run all Python + Rust tests"
	@echo "  make test-py        Run Python unit/integration test suite"
	@echo "  make test-rs        Run Rust unit tests"
	@echo "  make check          Compile-check Rust and syntax-check Python"
	@echo "  make clean          Remove build artifacts"

build:
	$(CARGO) build

build-release:
	$(CARGO) build --release

check:
	$(CARGO) check --all-targets
	$(PYTHON) -m compileall -q kalshi_trader training tools tests

test-py:
	$(PYTHON) -m unittest discover -s tests -v

test-rs:
	$(CARGO) test

test: test-py test-rs

clean:
	$(CARGO) clean
	find . -type d -name "__pycache__" -exec rm -rf {} +
