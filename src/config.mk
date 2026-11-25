#
#	USE_ONNX selects the kernel that evaluates the model.
#
#	1 (the default): kernel-onnx.c calls the ONNX graph that onnx-mlir
#	compiles from model_iris.onnx. The UxHw SDK ships onnx-mlir; a native
#	build without the SDK needs your own (see ONNX_MLIR_INSTALL in the
#	top-level Makefile).
#	0: kernel.c, the plain C port with the weights of iris-modelWeights.h,
#	which builds anywhere.
#
#	Both the native Makefile and the Signaloid build include this file, so
#	the choice applies to every build. Override it on the command line or
#	in the environment, e.g. `make USE_ONNX=0 local-build`.
#
USE_ONNX ?= 1

ifeq ($(USE_ONNX),1)
SOURCES =\
	main.c\
	kernel-onnx.c\
	kernel-inputs.c\
	common.c\
	utilities.c\
	model_iris.onnx

#
#	The ONNX-MLIR runtime header ships with the SDK's LLVM. LLVM_INSTALL is
#	defined by the SDK's make include, which the Signaloid build reads after
#	this file, and by the native Makefile.
#
CFLAGS += -I$(LLVM_INSTALL)/include
else
SOURCES =\
	main.c\
	kernel.c\
	kernel-inputs.c\
	common.c\
	utilities.c
endif
