.PHONY: help check-build-deps check-deps install-deps tree ln submodule install build install-wheel clean rebuild test format update

# ---------------------------
# Build resource controls
# ---------------------------
# Use broad translation-unit parallelism without multiplying it by a large
# number of NVCC frontend threads.  Users can override either dimension.
#   make build MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2 NVCC_THREADS=1
NPROC ?= $(shell nproc 2>/dev/null || echo 1)
# Start from half the CPUs, then cap by current MemAvailable using a measured
# 12 GiB per heavy CUDA translation unit and a 24 GiB host reserve.
MAX_JOBS ?= $(shell cores=$(NPROC); jobs=$$((cores / 2)); \
	available_kb=$$(awk '/MemAvailable:/ {print $$2}' /proc/meminfo 2>/dev/null); \
	if [ "$${available_kb:-0}" -gt 25165824 ]; then \
		memory_jobs=$$(((available_kb - 25165824) / 12582912)); \
		[ $$memory_jobs -lt $$jobs ] && jobs=$$memory_jobs; \
	fi; \
	[ $$jobs -lt 1 ] && jobs=1; [ $$jobs -gt 32 ] && jobs=32; echo $$jobs)
CMAKE_BUILD_PARALLEL_LEVEL ?= $(MAX_JOBS)
NVCC_THREADS ?= 2
SGL_KERNEL_CACHE_ROOT ?= $(abspath ../work_dirs/.cache/sglang-build)
UV_BUILD_DIR ?= $(SGL_KERNEL_CACHE_ROOT)/build/$(notdir $(abspath ..))/wheel
CMAKE_POLICY_VERSION_MINIMUM ?= 3.5
CCACHE_DIR ?= $(SGL_KERNEL_CACHE_ROOT)/ccache
CCACHE_MAXSIZE ?= 10G
SGL_KERNEL_FLASHMLA_SOURCE_DIR ?= $(abspath ../3rdparty/FlashMLA)
SGL_KERNEL_FLASHMLA_ENABLE_SM100 ?= OFF
CMAKE_ARGS += -DFETCHCONTENT_BASE_DIR=$(UV_BUILD_DIR)/_deps
CMAKE_ARGS += -DSGL_KERNEL_COMPILE_THREADS=$(NVCC_THREADS)
CMAKE_ARGS += -DSGL_KERNEL_FLASHMLA_SOURCE_DIR=$(SGL_KERNEL_FLASHMLA_SOURCE_DIR)
CMAKE_ARGS += -DSGL_KERNEL_FLASHMLA_ENABLE_SM100=$(SGL_KERNEL_FLASHMLA_ENABLE_SM100)
SGL_KERNEL_PYTHON ?= /usr/bin/python

# Optional GitHub mirror for FetchContent (e.g. internal artifactory).
# Empty -> CMakeLists.txt default (github.com).
GITHUB_ARTIFACTORY ?=
ifneq ($(strip $(GITHUB_ARTIFACTORY)),)
CMAKE_ARGS += -DGITHUB_ARTIFACTORY=$(GITHUB_ARTIFACTORY)
endif

# Show help for each target
help: ## Show this help message
	@echo "Available targets:"
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

check-build-deps: ## Check build dependencies in the shared Python
	@command -v uv >/dev/null 2>&1 || (echo "Missing uv; install it before building" >&2; exit 1)
	@test -x $(SGL_KERNEL_PYTHON) || (echo "Shared Python not found: $(SGL_KERNEL_PYTHON)" >&2; exit 1)
	@$(SGL_KERNEL_PYTHON) -c 'import scikit_build_core' 2>/dev/null || (echo "Missing scikit-build-core in $(SGL_KERNEL_PYTHON)" >&2; exit 1)

check-deps: check-build-deps ## Check additional formatting dependencies
	@command -v isort >/dev/null 2>&1 || (echo "Missing isort; run 'make install-deps'" >&2; exit 1)
	@command -v black >/dev/null 2>&1 || (echo "Missing black; run 'make install-deps'" >&2; exit 1)

install-deps: ## Install Python formatting tools (isort and black)
	pip install scikit-build-core isort black

tree: ## Show project directory structure
	@tree --prune -I "__pycache__|*.egg-info|*.so|build|3rdparty|dist"

submodule: ## Initialize and update git submodules
	@git submodule update --init --recursive

ln: submodule ## Create compilation database
	@rm -rf build && mkdir build && cd build && cmake .. -DCMAKE_EXPORT_COMPILE_COMMANDS=YES -DCMAKE_POLICY_VERSION_MINIMUM=3.5

install: submodule ## Install package in development mode
	@pip install -e . --no-build-isolation

build: check-build-deps submodule ## Build the wheel package
	@mkdir -p $(UV_BUILD_DIR) $(CCACHE_DIR) && \
		ccache --dir $(CCACHE_DIR) --set-config=max_size=$(CCACHE_MAXSIZE) >/dev/null && \
		rm -rf dist/* && \
		CCACHE_DIR=$(CCACHE_DIR) \
		CCACHE_BASEDIR=$(abspath ..) \
		CCACHE_COMPILERCHECK=content \
		CCACHE_NOHASHDIR=true \
		CMAKE_POLICY_VERSION_MINIMUM=$(CMAKE_POLICY_VERSION_MINIMUM) \
		MAX_JOBS=$(MAX_JOBS) \
		CMAKE_BUILD_PARALLEL_LEVEL=$(CMAKE_BUILD_PARALLEL_LEVEL) \
		CMAKE_ARGS="$(CMAKE_ARGS)" \
		uv build --python $(SGL_KERNEL_PYTHON) --wheel -Cbuild-dir=$(UV_BUILD_DIR) . --verbose --color=always --no-build-isolation

install-wheel: build ## Install the built wheel into the shared Python user site
	@$(SGL_KERNEL_PYTHON) -m pip install --user dist/*whl --force-reinstall --no-deps --break-system-packages

clean: ## Remove build artifacts
	@rm -rf build dist *.egg-info

rebuild: clean submodule build ## Clean and rebuild the project
	@echo "Succeed to rebuild"

test: ## Run all tests
	@find tests -name "test_*.py" | xargs -n 1 python3

format: check-deps ## Format all source files
	@echo "Formatting source files..."
	@find csrc tests -name '*.cc' -o -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' | xargs clang-format -i
	@find python tests -name '*.py' | xargs isort
	@find python tests -name '*.py' | xargs black
	@pre-commit run --all-files

FILES_TO_UPDATE = python/sgl_kernel/version.py \
                 pyproject.toml \
                 pyproject_rocm.toml \
                 pyproject_cpu.toml

update: ## Update version numbers across project files. Usage: make update <new_version>
	@if [ -z "$(filter-out $@,$(MAKECMDGOALS))" ]; then \
		echo "Version required. Usage: make update <new_version>"; \
		exit 1; \
	fi
	@OLD_VERSION=$$(grep "version" python/sgl_kernel/version.py | cut -d '"' -f2); \
	NEW_VERSION=$(filter-out $@,$(MAKECMDGOALS)); \
	echo "Updating version from $$OLD_VERSION to $$NEW_VERSION"; \
	for file in $(FILES_TO_UPDATE); do \
		if [ "$(shell uname)" = "Darwin" ]; then \
			sed -i '' -e "s/$$OLD_VERSION/$$NEW_VERSION/g" $$file; \
		else \
			sed -i -e "s/$$OLD_VERSION/$$NEW_VERSION/g" $$file; \
		fi \
	done; \
	echo "Version update complete"

%:
	@:
