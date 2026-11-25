/*
 *	Copyright (c) 2026, Signaloid.
 *
 *	Permission is hereby granted, free of charge, to any person obtaining a copy
 *	of this software and associated documentation files (the "Software"), to deal
 *	in the Software without restriction, including without limitation the rights
 *	to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *	copies of the Software, and to permit persons to whom the Software is
 *	furnished to do so, subject to the following conditions:
 *
 *	The above copyright notice and this permission notice shall be included in all
 *	copies or substantial portions of the Software.
 *
 *	THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *	IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *	FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *	AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *	LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *	OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *	SOFTWARE.
 */

/*
 *	The ONNX implementation of the kernel. `config.mk` selects it with
 *	`USE_ONNX=1`, in place of the plain C implementation in `kernel.c`. The
 *	UxHw SDK's `onnx-mlir` compiles `model_iris.onnx` into `run_main_graph()`,
 *	which this file calls through the ONNX-MLIR runtime.
 */

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <OnnxMlirRuntime.h>
#include "kernel.h"
#include "common.h"

#ifndef __GLIBC__
/*
 *	The SDK's host ONNX-MLIR runtime library was compiled against glibc with
 *	fortified stdio and string functions, so its objects refer to the
 *	`__*_chk()` functions below. The UxHw build links statically against
 *	musl, which has no such functions, and the linker pulls those objects in
 *	with the tensor functions this file does use. These definitions resolve
 *	the references on any C library that does not provide them. glibc does,
 *	so they are compiled out there. Which of them a given SDK's library needs
 *	varies between SDK versions.
 */
int
__printf_chk(int flag, const char *  format, ...)
{
	va_list arguments;
	int     written;

	(void) flag;

	va_start(arguments, format);
	written = vprintf(format, arguments);
	va_end(arguments);

	return written;
}

int
__fprintf_chk(FILE * stream, int flag, const char *  format, ...)
{
	va_list arguments;
	int     written;

	(void) flag;

	va_start(arguments, format);
	written = vfprintf(stream, format, arguments);
	va_end(arguments);

	return written;
}

int
__snprintf_chk(char * buffer, size_t maximumLength, int flag, size_t bufferLength, const char *  format, ...)
{
	va_list arguments;
	int     written;

	(void) flag;
	(void) bufferLength;

	va_start(arguments, format);
	written = vsnprintf(buffer, maximumLength, format, arguments);
	va_end(arguments);

	return written;
}

char *
__strncpy_chk(char * destination, const char *  source, size_t length, size_t destinationLength)
{
	(void) destinationLength;

	return strncpy(destination, source, length);
}
#endif

enum
{
	kIrisOnnxInputRank      = 2,
	kIrisOnnxInputTensors   = 1,
	kIrisOnnxOutputIndex    = 0,
};

/**
 *	@brief	The entry point that `onnx-mlir` generates for the model's main graph.
 *
 *	@param	inputs	: A list holding one tensor of shape 1 x kInputDistributionIndexMax.
 *	@return		: A list holding one tensor of shape 1 x kOutputDistributionIndexMax, owned by the caller.
 */
OMTensorList *
run_main_graph(OMTensorList * inputs);

/**
 *	@brief	Evaluate the network on one set of measurements.
 *
 *	@param	inputVariables	: The input variables, the four measurements in centimetres.
 *	@param	outputVariables	: The output variables, the three species probabilities.
 */
static void
calculateOutput(
	const float *   inputVariables,
	float *         outputVariables)
{
	/*
	 *	A tensor does not own its data and `omTensorCreate` takes a mutable
	 *	pointer, so the inputs are copied into a buffer the tensor can refer
	 *	to for the duration of the call.
	 */
	float           inputData[kInputDistributionIndexMax];
	const int64_t   inputShape[kIrisOnnxInputRank] = { 1, kInputDistributionIndexMax };
	OMTensor *      inputTensor;
	OMTensorList *  inputList;
	OMTensorList *  outputList;
	const float *   outputData;

	for (size_t ii = 0; ii < kInputDistributionIndexMax; ii++)
	{
		inputData[ii] = inputVariables[ii];
	}

	inputTensor = omTensorCreate(inputData, inputShape, kIrisOnnxInputRank, ONNX_TYPE_FLOAT);

	if (inputTensor == NULL)
	{
		fatal("Could not create the model input tensor.");
	}

	/*
	 *	The list takes ownership of the tensor and destroys it with the list.
	 */
	inputList = omTensorListCreate(&inputTensor, kIrisOnnxInputTensors);

	if (inputList == NULL)
	{
		fatal("Could not create the model input tensor list.");
	}

	outputList = run_main_graph(inputList);

	if (outputList == NULL)
	{
		fatal("The model's main graph failed.");
	}

	/*
	 *	The output tensor is destroyed with its list, so the probabilities are
	 *	copied out first. Each output is written exactly once.
	 */
	outputData = omTensorGetDataPtr(omTensorListGetOmtByIndex(outputList, kIrisOnnxOutputIndex));

	for (size_t ii = 0; ii < kOutputDistributionIndexMax; ii++)
	{
		outputVariables[ii] = outputData[ii];
	}

	omTensorListDestroy(inputList);
	omTensorListDestroy(outputList);

	return;
}

void
calculateOutputUxHw(
	const KernelParameters *    parameters,
	size_t                      outputSelect,
	float *                     outputVariables)
{
	float inputVariables[kInputDistributionIndexMax];

	/*
	 *	The SoftMax couples the three outputs, so all of them are computed
	 *	whatever output is selected.
	 */
	(void) outputSelect;

	setInputVariables(parameters, inputVariables);
	calculateOutput(inputVariables, outputVariables);

	return;
}

void
calculateOutputMonteCarlo(
	const KernelParameters *    parameters,
	size_t                      outputSelect,
	size_t                      numberOfMonteCarloIterations,
	float *                     outputVariables,
	float *                     monteCarloOutputSamples)
{
	float inputVariables[kInputDistributionIndexMax];

	for (size_t ii = 0; ii < numberOfMonteCarloIterations; ii++)
	{
		setInputVariables(parameters, inputVariables);
		calculateOutput(inputVariables, outputVariables);
		monteCarloOutputSamples[ii] = outputVariables[outputSelect];
	}

	return;
}
