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

#include <math.h>
#include <stddef.h>
#include "kernel.h"
#include "iris-modelTypes.h"
#include "iris-modelWeights.h"

/*
 *	The demo indexes the inputs and outputs of the model by the enums in
 *	`kernel.h`, so a regenerated `iris-modelWeights.h` of other widths
 *	fails here rather than at run time.
 */
_Static_assert(
	(size_t) kIrisModelInputSize == (size_t) kInputDistributionIndexMax,
	"The model's input size is not the demo's number of inputs."
);
_Static_assert(
	(size_t) kIrisModelOutputSize == (size_t) kOutputDistributionIndexMax,
	"The model's output size is not the demo's number of outputs."
);

/**
 *	@brief	Evaluate one fully connected layer, `layerOutputs = layerInputs * weights + biases`.
 *
 *	@param	layer		: The layer to evaluate.
 *	@param	layerInputs	: The `layer->inputSize` inputs.
 *	@param	layerOutputs	: The `layer->outputSize` outputs.
 */
static void
calculateFullyConnectedLayer(
	const IrisModelLayer *  layer,
	const float *           layerInputs,
	float *                 layerOutputs)
{
	for (size_t outputIndex = 0; outputIndex < layer->outputSize; outputIndex++)
	{
		float accumulator = layer->biases[outputIndex];

		for (size_t inputIndex = 0; inputIndex < layer->inputSize; inputIndex++)
		{
			accumulator += layerInputs[inputIndex] * layer->weights[(inputIndex * layer->outputSize) + outputIndex];
		}

		layerOutputs[outputIndex] = accumulator;
	}

	return;
}

/**
 *	@brief	Apply the ReLU activation in place.
 *
 *	`fmaxf` rather than a comparison, so that a distributional value is
 *	clamped as a whole rather than branched on.
 *
 *	@param	values	: The values to clamp at zero.
 *	@param	count	: The number of values.
 */
static void
applyRectifiedLinearUnit(float * values, size_t count)
{
	for (size_t ii = 0; ii < count; ii++)
	{
		values[ii] = fmaxf(values[ii], 0.0f);
	}

	return;
}

/**
 *	@brief	Apply the SoftMax activation, `probabilities[ii] = exp(logits[ii]) / sum(exp(logits))`.
 *
 *	The exponentials overwrite `logits`, which is scratch space by then, so
 *	that each probability is written exactly once. A trace on the output
 *	variables then records one value per run, rather than an intermediate
 *	exponential as well.
 *
 *	No maximum is subtracted from the logits first. The logits of this model
 *	stay within about ±25 over the range of the Iris dataset, far from where
 *	`expf` overflows, and subtracting a maximum would be a further operation
 *	on the distributions for no numerical gain.
 *
 *	@param	logits		: The `count` logits, overwritten with their exponentials.
 *	@param	probabilities	: The `count` probabilities.
 *	@param	count		: The number of logits.
 */
static void
applySoftMax(float * logits, float *  probabilities, size_t count)
{
	float sumOfExponentials = 0.0f;

	for (size_t ii = 0; ii < count; ii++)
	{
		logits[ii]          = expf(logits[ii]);
		sumOfExponentials   += logits[ii];
	}

	for (size_t ii = 0; ii < count; ii++)
	{
		probabilities[ii] = logits[ii] / sumOfExponentials;
	}

	return;
}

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
	 *	Two buffers are enough: every layer reads the one the layer before it
	 *	wrote and writes the other.
	 */
	float           activationBuffers[2][kIrisModelMaxLayerWidth];
	const float *   layerInputs     = inputVariables;
	float *         layerOutputs    = activationBuffers[0];

	for (size_t layerIndex = 0; layerIndex < kIrisModelLayerCount; layerIndex++)
	{
		const IrisModelLayer * layer = &kIrisModelLayers[layerIndex];

		layerOutputs = activationBuffers[layerIndex % 2];
		calculateFullyConnectedLayer(layer, layerInputs, layerOutputs);

		/*
		 *	No activation on the output layer: its logits reach the SoftMax intact.
		 */
		if (layerIndex + 1 < kIrisModelLayerCount)
		{
			applyRectifiedLinearUnit(layerOutputs, layer->outputSize);
		}

		layerInputs = layerOutputs;
	}

	/*
	 *	`layerOutputs` holds the logits of the output layer and is scratch space from here on.
	 */
	applySoftMax(layerOutputs, outputVariables, kIrisModelOutputSize);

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
