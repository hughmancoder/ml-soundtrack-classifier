.PHONY: help gui summarize-data download-openmic build-manifest build-mixtures package-gui \
	separate-cass extract-sed-embeddings train-sed train-lora eval-sed sed-pipeline run-ablations \
	test pytest-all clean-sed clean-cache clean-data clean \
	train-rnn resume-rnn test-rnn rnn-pipeline precompute-features \
	train-ast test-ast ast-pipeline \
	train-cnn resume-cnn test-cnn \
	download-archive slice-chmusic slice-film debug clean-ast

PYTHON ?= $(shell if [ -f "venv/bin/python" ]; then echo "venv/bin/python"; elif [ -f ".venv/bin/python" ]; then echo ".venv/bin/python"; elif [ -f "$(HOME)/.pyenv/shims/python3" ]; then echo "$(HOME)/.pyenv/shims/python3"; else echo "python3"; fi)

# macOS guard: prevent TensorFlow/Keras symbol conflicts with torch & pyarrow
sed_env = USE_TF=0 USE_TORCH=1 PYTHONPATH=src

# SED pipeline defaults (override on the CLI, e.g. `make train-sed sed_epochs=30 sed_loss=bce`)
sed_mert ?= culturemert
sed_extract_device ?= mps
sed_device ?= cpu
sed_cache_dir ?= data/cache/embeddings
sed_extra_cache_dir ?=
sed_checkpoint ?= models/fusion_sed_best.pt
sed_epochs ?= 20
sed_batch_size ?= 16
sed_lr ?= 0.0005
sed_loss ?= asl
sed_mix_ratio ?= 0.85
sed_phase ?= all
ablation_stage ?= all

help:
	@echo "ML Soundtrack Classifier"
	@echo ""
	@echo "GUI & Data:"
	@echo "  make gui                     Launch the Gradio desktop GUI (Fusion SED default)"
	@echo "  make summarize-data          Summarize full dataset, manifest, mixtures & models"
	@echo "  make download-openmic        Download balanced OpenMIC-2018 subset (~48 MB)"
	@echo "  make build-manifest          Build unified leakage-free JSONL/Parquet manifest"
	@echo "  make build-mixtures          Synthesize 10s degraded mixtures (24 kHz / 75 Hz)"
	@echo "  make package-gui             Package standalone macOS GUI app"
	@echo ""
	@echo "SED Pipeline & Ablations:"
	@echo "  make separate-cass input=... Stage 0 BandIt (DnR) isolation (sed_mix_ratio=$(sed_mix_ratio))"
	@echo "  make extract-sed-embeddings  Cache MERT/CultureMERT embeddings (sed_mert=$(sed_mert), device=$(sed_extract_device))"
	@echo "  make train-sed               Stage 1: Train frozen-backbone Fusion SED (device=$(sed_device))"
	@echo "  make train-lora              Stage 2: Optional LoRA fine-tuning on MERT attention"
	@echo "  make eval-sed                Evaluate checkpoint (mAP, Macro-F1, PSDS, confusions)"
	@echo "  make sed-pipeline            Run unified CLI (sed_phase=$(sed_phase), optional input=...)"
	@echo "  make run-ablations           Dry-run controlled ablations (ablation_stage=$(ablation_stage))"
	@echo ""
	@echo "  Key overrides: sed_mert=culturemert|mert  sed_device=cpu|mps  sed_extract_device=mps|cpu"
	@echo "                 sed_epochs=20  sed_batch_size=16  sed_lr=0.0005  sed_loss=asl|bce"
	@echo "                 sed_cache_dir=...  sed_extra_cache_dir=...  sed_checkpoint=...  sed_mix_ratio=0.85"
	@echo "  Docs: docs/training.md | docs/data.md | docs/structure.md | docs/methods/sed_pipeline.md"
	@echo ""
	@echo "Testing & Cleanup:"
	@echo "  make test                    Run complete test suite (pytest-all alias)"
	@echo "  make clean-sed               Remove SED manifests, mixtures, caches & BandIt stems"
	@echo "  make clean-cache             Remove Python caches and build artifacts"
	@echo "  make clean-data              Remove all generated data caches and debug files"
	@echo "  make clean                   Run clean-cache + clean-data"
	@echo ""
	@echo "Legacy Baselines:"
	@echo "  CRNN: train-rnn | resume-rnn | test-rnn | rnn-pipeline | precompute-features"
	@echo "  AST : train-ast | test-ast | ast-pipeline | clean-ast"
	@echo "  CNN : train-cnn | resume-cnn | test-cnn"
	@echo "  Data: download-archive | slice-chmusic | slice-film | debug"
	@echo ""

# ==============================================================================
# GUI & Data
# ==============================================================================
gui:
	@echo "Launching Desktop GUI application..."
	$(sed_env) $(PYTHON) -m soundtrack_classifier.gui

summarize-data:
	$(sed_env) $(PYTHON) scripts/data/summarize_data.py

download-openmic:
	$(sed_env) $(PYTHON) scripts/data/download_openmic_subset.py

build-manifest:
	$(sed_env) $(PYTHON) src/data/build_manifest.py

build-mixtures:
	$(sed_env) $(PYTHON) src/data/mixer.py

package-gui:
	@echo "Packaging standalone macOS GUI application and zip for distribution..."
	bash scripts/package_mac_app.sh

# ==============================================================================
# Four-Stage Cached-Embedding SED Pipeline & Ablations
# ==============================================================================
separate-cass:
	@if [ -z "$(input)" ]; then \
		echo "Error: input is not set. Usage: make separate-cass input=\"path/to/film.wav\""; \
		exit 1; \
	fi
	$(sed_env) $(PYTHON) src/preprocess/separate_cass.py --input "$(input)" --stem-mix-ratio $(sed_mix_ratio)

extract-sed-embeddings:
	$(sed_env) $(PYTHON) src/features/extract_embeddings.py \
		--mert-model $(sed_mert) \
		--device $(sed_extract_device) \
		--output-dir $(sed_cache_dir)

train-sed:
	$(sed_env) $(PYTHON) src/train_sed.py \
		--cache-dir $(sed_cache_dir) \
		$(if $(strip $(sed_extra_cache_dir)),--extra-cache-dir $(sed_extra_cache_dir),) \
		--checkpoint $(sed_checkpoint) \
		--device $(sed_device) \
		--epochs $(sed_epochs) \
		--batch-size $(sed_batch_size) \
		--lr $(sed_lr) \
		--loss $(sed_loss)

train-lora:
	$(sed_env) $(PYTHON) src/train_lora.py \
		--mert-model $(sed_mert) \
		--stage1-checkpoint $(sed_checkpoint) \
		--device $(sed_extract_device)

eval-sed:
	@manifest="$(sed_cache_dir)/cache_manifest.json"; \
	if [ ! -f "$$manifest" ]; then \
		manifest="$$(ls -t "$(sed_cache_dir)"/*/cache_manifest.json 2>/dev/null | head -n 1)"; \
	fi; \
	if [ -z "$$manifest" ] || [ ! -f "$$manifest" ]; then \
		echo "Error: No cache_manifest.json found under $(sed_cache_dir). Run 'make extract-sed-embeddings' first."; \
		exit 1; \
	fi; \
	$(sed_env) $(PYTHON) src/eval/metrics.py --checkpoint "$(sed_checkpoint)" --cache-manifest "$$manifest"

sed-pipeline:
	@if [ -z "$(input)" ]; then \
		$(sed_env) $(PYTHON) scripts/cli/sed_pipeline.py --phase $(sed_phase); \
	else \
		$(sed_env) $(PYTHON) scripts/cli/sed_pipeline.py "$(input)" --phase $(sed_phase); \
	fi

run-ablations:
	$(sed_env) $(PYTHON) scripts/cli/run_ablations.py --stage $(ablation_stage) --dry-run

# ==============================================================================
# Testing & Cleanup
# ==============================================================================
test:
	$(sed_env) $(PYTHON) -m pytest tests/ -q

pytest-all: test

clean-sed:
	@echo "Cleaning SED generated manifests, mixtures, embedding caches, and BandIt stems..."
	rm -rf data/manifests data/mixtures data/cache/embeddings data/stems/bandit

clean-cache:
	@echo "Cleaning Python cache and build artifacts..."
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.py[cod]" -delete
	find . -type f -name ".DS_Store" -delete
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info

clean-data: clean-ast clean-sed
	@echo "Cleaning precomputed feature caches and debug files..."
	rm -rf data/features_cqt_hpss data/debug

clean: clean-cache clean-data
	@echo "All caches, generated data, and build artifacts cleaned."

# ==============================================================================
# Legacy Baselines (CRNN, AST, CNN) & Raw Data Helpers
# ==============================================================================
audio ?= data/test/come-drink-with-me/Come Drink With Me.wav
cuesheet ?= data/test/come-drink-with-me/Film Music Cue Sheet for Come Drink with Me (English) - English Version.csv
mapping ?= data/test/come-drink-with-me/instrument_mapping.json
rnn_model ?= models/crnn_best.pt
rnn_eval_output ?= reports/inference_eval_crnn_come_drink_with_me.json
ast_model ?= models/ast_probing_head.pt
ast_eval_output ?= reports/ast_inference_eval_come_drink_with_me.json
cnn_model ?= models/resnet50_cnn.pt
cnn_eval_output ?= reports/cnn_inference_eval_come_drink_with_me.json

train-rnn:
	PYTHONPATH=src $(PYTHON) src/train_rnn.py

resume-rnn:
	PYTHONPATH=src $(PYTHON) src/train_rnn.py --resume models/crnn.pt

test-rnn:
	PYTHONPATH=src $(PYTHON) src/soundtrack_classifier/rnn/test_rnn.py \
		--audio "$(audio)" --model "$(rnn_model)" --cuesheet "$(cuesheet)" \
		--mapping "$(mapping)" --output "$(rnn_eval_output)"

rnn-pipeline:
	@if [ -z "$(input)" ]; then \
		echo "Error: input is not set. Usage: make rnn-pipeline input=\"path/to/audio.wav\""; \
		exit 1; \
	fi
	PYTHONPATH=src $(PYTHON) scripts/cli/rnn_pipeline.py "$(input)"

precompute-features:
	PYTHONPATH=src $(PYTHON) scripts/precompute_cqt_hpss.py

train-ast:
	PYTHONPATH=src $(PYTHON) src/train_ast.py

test-ast:
	PYTHONPATH=src $(PYTHON) src/soundtrack_classifier/ast/test_ast.py \
		--audio "$(audio)" --model "$(ast_model)" --cuesheet "$(cuesheet)" \
		--mapping "$(mapping)" --output "$(ast_eval_output)"

ast-pipeline:
	@if [ -z "$(input)" ]; then \
		PYTHONPATH=src $(PYTHON) scripts/cli/ast_pipeline.py --phase score; \
	else \
		PYTHONPATH=src $(PYTHON) scripts/cli/ast_pipeline.py "$(input)" --phase score; \
	fi

clean-ast:
	rm -rf data/ast data/stems

train-cnn:
	PYTHONPATH=src $(PYTHON) src/train_cnn.py

resume-cnn:
	PYTHONPATH=src $(PYTHON) src/train_cnn.py --resume models/resnet50_cnn.pt

test-cnn:
	PYTHONPATH=src $(PYTHON) src/soundtrack_classifier/cnn/test_cnn.py \
		--audio "$(audio)" --model "$(cnn_model)" --cuesheet "$(cuesheet)" \
		--mapping "$(mapping)" --output "$(cnn_eval_output)"

download-archive:
	PYTHONPATH=src $(PYTHON) scripts/data/download_ch_music_archive.py

slice-chmusic:
	PYTHONPATH=src $(PYTHON) scripts/data/slice_chmusic.py

slice-film:
	PYTHONPATH=src $(PYTHON) scripts/data/slice_film.py

debug:
	PYTHONPATH=src $(PYTHON) scripts/data/debug_samples.py --output-dir data/debug --num-samples 3
