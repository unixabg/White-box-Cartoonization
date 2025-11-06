# Makefile (minimal + run)
PY       ?= python3
VENV_DIR ?= .venv
PY_BIN    = $(VENV_DIR)/bin/python3
PIP_BIN   = $(VENV_DIR)/bin/pip

SCRIPT     ?= test_code/cartoonize.py
INPUT_DIR  ?= test_code/test_images
OUTPUT_DIR ?= test_code/cartoonized_images
MODEL_PATH ?= test_code/saved_models

.PHONY: setup run clean help

help:
	@echo "Targets:"
	@echo "  setup     - create venv and install requirements"
	@echo "  run       - run cartoonize.py (uses script's defaults), make run INPUT_DIR=./data/images OUTPUT_DIR=./results MODEL_PATH=./weights"

	@echo "  clean     - remove venv and Python build artifacts"
	@echo "  help      - show help for targets"

setup:
	@test -d "$(VENV_DIR)" || $(PY) -m venv "$(VENV_DIR)"
	@$(PIP_BIN) install --upgrade pip wheel
	@$(PIP_BIN) install -r requirements.txt

run: setup
	@$(PY_BIN) $(SCRIPT) \
		--input_dir $(INPUT_DIR) \
		--output_dir $(OUTPUT_DIR) \
		--model_path $(MODEL_PATH)

clean:
	rm -rf "$(VENV_DIR)" __pycache__ .pytest_cache *.egg-info build dist

