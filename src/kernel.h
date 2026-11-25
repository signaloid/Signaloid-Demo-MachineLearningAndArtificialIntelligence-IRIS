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

#pragma once

#include <stdbool.h>
#include <stddef.h>

/*
 *	The inputs are the four measurements of an iris flower, in centimetres,
 *	in the order the model takes them.
 */
typedef enum
{
	kInputDistributionIndexSepalLength = 0,
	kInputDistributionIndexSepalWidth,
	kInputDistributionIndexPetalLength,
	kInputDistributionIndexPetalWidth,
	kInputDistributionIndexMax,
} InputDistributionIndex;

/*
 *	The outputs are the SoftMax probabilities of the three species, in the
 *	order the model produces them.
 */
typedef enum
{
	kOutputDistributionIndexSetosa = 0,
	kOutputDistributionIndexVersicolor,
	kOutputDistributionIndexVirginica,
	kOutputDistributionIndexMax,
} OutputDistributionIndex;

/*
 *	The default measurements, and the half-width of the uniform distribution
 *	around each of them when it is not given on the command line. A half-width
 *	of 0.1 cm is a measurement with a ruler good to a millimetre.
 */
#define kIrisDefaultSepalLengthCentimetres          (6.2f)
#define kIrisDefaultSepalWidthCentimetres           (2.2f)
#define kIrisDefaultPetalLengthCentimetres          (4.5f)
#define kIrisDefaultPetalWidthCentimetres           (1.5f)
#define kIrisDefaultMeasurementHalfWidthCentimetres (0.1f)

/**
 *	@brief	Measurements consumed by the kernels. The caller populates it
 *		from the command-line arguments (and, with `-i`, from the input
 *		CSV file, read before timing starts), so the kernels do not
 *		depend on the demo's `CommandLineArguments`.
 */
typedef struct
{
	/*
	 *	The measurements given explicitly, in centimetres. Only the entries
	 *	whose `isInputVariableSet` flag is true are used, unless
	 *	`isInputFromFileEnabled` is true.
	 */
	float   inputVariables[kInputDistributionIndexMax];
	bool    isInputVariableSet[kInputDistributionIndexMax];
	/*
	 *	Whether `inputVariables` holds all four measurements read from the
	 *	input CSV file (UxHw mode only). If so, they replace both the
	 *	command-line measurements and the default distributions.
	 */
	bool    isInputFromFileEnabled;
} KernelParameters;

/**
 *	@brief	Set the input variables either from the given measurements or via UxHw calls.
 *		If `parameters->isInputFromFileEnabled`, all four are the
 *		measurements read from the input file. Otherwise, a measurement
 *		not set in `parameters` is uniformly distributed within
 *		`kIrisDefaultMeasurementHalfWidthCentimetres` of its default.
 *
 *	@param	parameters	: The measurements and which of them are set.
 *	@param	inputVariables	: The input variables.
 */
void
setInputVariables(
	const KernelParameters *    parameters,
	float *                     inputVariables);

/**
 *	@brief	Calculate the output in UxHw mode, i.e., evaluate the Iris multilayer perceptron once.
 *
 *	All three species probabilities are computed on every call, whatever
 *	output is selected on the command line, because the SoftMax of each
 *	output depends on every logit.
 *
 *	There are two implementations, selected by USE_ONNX in `config.mk`:
 *	`kernel-onnx.c` calls the ONNX graph compiled by the UxHw SDK's onnx-mlir,
 *	and `kernel.c` is the plain C port with the weights of `iris-modelWeights.h`.
 *	The UxHw and Monte Carlo entry points evaluate the same network.
 *	The four measurements are set with `setInputVariables()`.
 *
 *	@param	parameters	: The measurements and which of them are set.
 *	@param	outputSelect	: The selected output. Unused: all three outputs are computed.
 *	@param	outputVariables	: The output variables, the three species probabilities.
 */
void
calculateOutputUxHw(
	const KernelParameters *    parameters,
	size_t                      outputSelect,
	float *                     outputVariables);

/**
 *	@brief	Calculate the output in Monte Carlo mode.
 *
 *	Runs `numberOfMonteCarloIterations` iterations. Each
 *	one draws the four measurements with `setInputVariables()`, evaluates
 *	the network, and stores the selected output as one sample.
 *
 *	@param	parameters			: The measurements and which of them are set.
 *	@param	outputSelect			: The output to record as one sample per iteration.
 *	@param	numberOfMonteCarloIterations	: The number of iterations.
 *	@param	outputVariables			: The output variables of the last iteration.
 *	@param	monteCarloOutputSamples		: One sample of the selected output per iteration.
 */
void
calculateOutputMonteCarlo(
	const KernelParameters *    parameters,
	size_t                      outputSelect,
	size_t                      numberOfMonteCarloIterations,
	float *                     outputVariables,
	float *                     monteCarloOutputSamples);
