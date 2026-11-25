#
#	Top-level Makefile for native Monte Carlo builds and model regeneration.
#
#	Build the native Monte Carlo executable with:
#
#		make local-build
#
#	This builds the demo against the host toolchain and the UxHw
#	compatibility shim in `submodules/compat`, rather than against the
#	Signaloid cloud compiler.
#
#	The kernel is selected by USE_ONNX in `src/config.mk`. With the default,
#	1, the model is the ONNX graph that onnx-mlir compiles. The UxHw SDK
#	ships onnx-mlir, so with the SDK set PATH_TO_UXHW_SDK. Without it, set
#	ONNX_MLIR_INSTALL to your own onnx-mlir installation. With USE_ONNX=0
#	the plain C kernel builds with neither.
#
#	Copyright (c) 2026, Signaloid.
#
#	Targets:
#	  local-build - Build for native execution with the UxHw compat layer
#	  local-run   - Build and run the Monte Carlo engine for every output
#	  gen-model   - Retrain the Iris MLP and write models/model_iris.onnx
#	  gen-weights - Regenerate src/iris-modelWeights.h from the ONNX model
#	  clean       - Remove build artifacts
#

#
#	Include `config.mk` first, so that the variables it sets cannot
#	overwrite the ones this Makefile defines below. `config.mk` is the
#	source list shared with the Signaloid cloud build, and selects the kernel.
#
include src/config.mk

CC		= gcc

PATH_TO_UXHW_SDK	?= /opt/project-yoshi-sdk
LLVM_INSTALL		= $(PATH_TO_UXHW_SDK)/installation-files/llvm_install

#
#	The onnx-mlir installation: its `bin/onnx-mlir`, the runtime header
#	`include/OnnxMlirRuntime.h` and the runtime library `lib/libcruntime.a`.
#	The UxHw SDK ships one in its LLVM. Without the SDK, point this at an
#	onnx-mlir you built or installed yourself.
#
ONNX_MLIR_INSTALL	?= $(LLVM_INSTALL)
ONNX_MLIR		= $(ONNX_MLIR_INSTALL)/bin/onnx-mlir

#
#	Use `gnu11` rather than `c11`: the UxHw compatibility shim calls the
#	POSIX `random()` and `srandom()`, which a strict ISO C dialect does
#	not declare.
#
#	`config.mk` adds the ONNX-MLIR runtime include path to CFLAGS, so this
#	appends rather than assigns.
#
CFLAGS		+= -std=gnu11 -Wall -Wextra -O3 -Isrc/
LDFLAGS		=
LIBS		= -lgsl -lgslcblas -lm

ifeq ($(USE_ONNX),1)
CFLAGS		+= -I$(ONNX_MLIR_INSTALL)/include
LIBS		:= $(ONNX_MLIR_INSTALL)/lib/libcruntime.a $(LIBS)
endif

#
#	Platform-specific paths (macOS with MacPorts or Homebrew).
#
UNAME := $(shell uname)
ifeq ($(UNAME), Darwin)
    ifneq ($(wildcard /opt/local/include/gsl),)
        CFLAGS  += -I/opt/local/include
        LDFLAGS += -L/opt/local/lib
    else ifneq ($(wildcard /opt/homebrew/include/gsl),)
        CFLAGS  += -I/opt/homebrew/include
        LDFLAGS += -L/opt/homebrew/lib
    else ifneq ($(wildcard /usr/local/include/gsl),)
        CFLAGS  += -I/usr/local/include
        LDFLAGS += -L/usr/local/lib
    endif
endif

PYTHON		?= python3

BINARY		= demo-native-mc
SRC_DIR		= src
BUILD_DIR	= build
SCRIPTS_DIR	= scripts
MODELS_DIR	= models

#
#	`config.mk` omits `uxhw.c`, because the Signaloid cloud compiler
#	provides the UxHw API natively. The native Monte Carlo build has to
#	compile the compatibility shim in explicitly.
#
PROJECT_C	= $(filter %.c,$(SOURCES)) uxhw.c
ONNX_MODELS	= $(filter %.onnx,$(SOURCES))

PROJECT_C_OBJ	= $(addprefix $(BUILD_DIR)/,$(PROJECT_C:.c=.o))
ONNX_OBJ	= $(addprefix $(BUILD_DIR)/,$(ONNX_MODELS:.onnx=.o))

.PHONY: local-build local-run gen-model gen-weights check-onnx-mlir clean

local-build: check-onnx-mlir $(BINARY)

$(BINARY): $(PROJECT_C_OBJ) $(ONNX_OBJ)
	$(CC) $(LDFLAGS) -o $@ $^ $(LIBS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

#
#	onnx-mlir compiles the model to an object for the host. It writes
#	`<name>.o` next to the path given with -o, and needs the shared
#	libraries of its installation on the loader path. The caller's
#	LD_LIBRARY_PATH is kept, as the Signaloid build does, for libraries the
#	installation does not ship, such as the libprotobuf.so.30 that the SDK's
#	onnx-mlir links.
#
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.onnx | $(BUILD_DIR)
	LD_LIBRARY_PATH=$(LD_LIBRARY_PATH):$(ONNX_MLIR_INSTALL)/lib $(ONNX_MLIR) --EmitObj -O2 --mtriple=$(shell $(CC) -dumpmachine) $< -o $(BUILD_DIR)/$*

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

check-onnx-mlir:
ifeq ($(USE_ONNX),1)
	@test -x "$(ONNX_MLIR)" -a -f "$(ONNX_MLIR_INSTALL)/include/OnnxMlirRuntime.h" \
		-a -f "$(ONNX_MLIR_INSTALL)/lib/libcruntime.a" || { \
		echo "USE_ONNX=1 needs onnx-mlir, and $(ONNX_MLIR_INSTALL) has no bin/onnx-mlir,"; \
		echo "include/OnnxMlirRuntime.h and lib/libcruntime.a."; \
		echo "With the UxHw SDK, set PATH_TO_UXHW_SDK to it. Without it, set ONNX_MLIR_INSTALL"; \
		echo "to your own onnx-mlir installation, or build the plain C kernel with USE_ONNX=0."; \
		exit 1; }
endif

local-run: local-build
	@echo "=== setosa (S=0) ==="
	./$(BINARY) -M 10000 -S 0 -T
	@echo ""
	@echo "=== versicolor (S=1) ==="
	./$(BINARY) -M 10000 -S 1 -T
	@echo ""
	@echo "=== virginica (S=2) ==="
	./$(BINARY) -M 10000 -S 2 -T

#
#	Retrain the model. The training script also writes the constants header
#	of the firmware it was written for, which this demo does not use, so that
#	header goes to the build directory.
#
gen-model: | $(BUILD_DIR)
	cd $(SCRIPTS_DIR) && $(PYTHON) gen_mlp_iris_onnx.py \
		--model-path ../$(MODELS_DIR)/model_iris.onnx \
		--header-path ../$(BUILD_DIR)/onnx_model_iris_constants.h

gen-weights:
	$(PYTHON) $(SCRIPTS_DIR)/extract_onnx_weights.py \
		--model-path $(MODELS_DIR)/model_iris.onnx \
		--header-path $(SRC_DIR)/iris-modelWeights.h

clean:
	rm -rf $(BUILD_DIR) $(BINARY)
