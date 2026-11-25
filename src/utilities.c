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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <uxhw.h>
#include "utilities.h"
#include "common.h"

/*
 *	The names of the inputs, in the order of `InputDistributionIndex`, for error messages.
 */
static const char * kInputVariableNames[kInputDistributionIndexMax] = {
	"sepal length",
	"sepal width",
	"petal length",
	"petal width",
};

void
printUsage(void)
{
	fprintf(stderr, "Example: Iris flower species classification with a multilayer perceptron, from uncertain measurements\n");
	fprintf(stderr, "\n");
	fprintf(stderr, "Outputs (-S):\n");
	fprintf(stderr, "\t0: Probability that the flower is Iris setosa\n");
	fprintf(stderr, "\t1: Probability that the flower is Iris versicolor\n");
	fprintf(stderr, "\t2: Probability that the flower is Iris virginica\n");
	fprintf(stderr, "\t3: All outputs (not in benchmarking or Monte Carlo mode)\n");
	fprintf(stderr, "\n");
	printCommonUsage();
	fprintf(
		stderr,
		"\t[-l, --sepal-length <sepal length in cm: float (Default: Uniform(%.1f, %.1f))>]\n"
		"\t[-w, --sepal-width <sepal width in cm: float (Default: Uniform(%.1f, %.1f))>]\n"
		"\t[-L, --petal-length <petal length in cm: float (Default: Uniform(%.1f, %.1f))>]\n"
		"\t[-W, --petal-width <petal width in cm: float (Default: Uniform(%.1f, %.1f))>]\n",
		kIrisDefaultSepalLengthCentimetres - kIrisDefaultMeasurementHalfWidthCentimetres,
		kIrisDefaultSepalLengthCentimetres + kIrisDefaultMeasurementHalfWidthCentimetres,
		kIrisDefaultSepalWidthCentimetres - kIrisDefaultMeasurementHalfWidthCentimetres,
		kIrisDefaultSepalWidthCentimetres + kIrisDefaultMeasurementHalfWidthCentimetres,
		kIrisDefaultPetalLengthCentimetres - kIrisDefaultMeasurementHalfWidthCentimetres,
		kIrisDefaultPetalLengthCentimetres + kIrisDefaultMeasurementHalfWidthCentimetres,
		kIrisDefaultPetalWidthCentimetres - kIrisDefaultMeasurementHalfWidthCentimetres,
		kIrisDefaultPetalWidthCentimetres + kIrisDefaultMeasurementHalfWidthCentimetres
	);
	fprintf(stderr, "\n");

	return;
}

/**
 *	@brief	Set the default values for the command line arguments.
 *
 *	@param	arguments	: command line arguments pointer.
 *	@return			: `kCommonConstantReturnTypeSuccess` if successful, else `kCommonConstantReturnTypeError`.
 */
static CommonConstantReturnType
setDefaultCommandLineArguments(CommandLineArguments * arguments)
{
	if (arguments == NULL)
	{
		fprintf(stderr, "Error: The provided pointer to arguments is NULL.\n");

		return kCommonConstantReturnTypeError;
	}

	/*
	 *	Older GCC versions have a bug which gives a spurious warning for the C universal zero
	 *	initializer `{0}`. Any workaround makes the code less portable or prevents the common code
	 *	from adding new fields to the `CommonCommandLineArguments` struct. Therefore, we surpress
	 *	this warning.
	 *
	 *	See https://gcc.gnu.org/bugzilla/show_bug.cgi?id=53119.
	 */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-braces"
	*arguments = (CommandLineArguments) {
		.common             = (CommonCommandLineArguments) { 0 },
		.kernelParameters   = (KernelParameters) {
			.inputVariables         = { 0 },
			.isInputVariableSet     = { false },
			.isInputFromFileEnabled = false,
		},
	};
#pragma GCC diagnostic pop

	return kCommonConstantReturnTypeSuccess;
}

CommonConstantReturnType
getCommandLineArguments(int argc, char *  argv[], CommandLineArguments *  arguments)
{
	const char * inputVariableArgs[kInputDistributionIndexMax] = { NULL };

	if (arguments == NULL)
	{
		fprintf(stderr, "Error: The provided pointer to arguments is NULL.\n");

		return kCommonConstantReturnTypeError;
	}

	if (setDefaultCommandLineArguments(arguments) != kCommonConstantReturnTypeSuccess)
	{
		return kCommonConstantReturnTypeError;
	}

	DemoOption options[] = {
		{
			.opt            = "l",
			.optAlternative = "sepal-length",
			.hasArg         = true,
			.foundArg       = &inputVariableArgs[kInputDistributionIndexSepalLength],
			.foundOpt       = NULL,
		},
		{
			.opt            = "w",
			.optAlternative = "sepal-width",
			.hasArg         = true,
			.foundArg       = &inputVariableArgs[kInputDistributionIndexSepalWidth],
			.foundOpt       = NULL,
		},
		{
			.opt            = "L",
			.optAlternative = "petal-length",
			.hasArg         = true,
			.foundArg       = &inputVariableArgs[kInputDistributionIndexPetalLength],
			.foundOpt       = NULL,
		},
		{
			.opt            = "W",
			.optAlternative = "petal-width",
			.hasArg         = true,
			.foundArg       = &inputVariableArgs[kInputDistributionIndexPetalWidth],
			.foundOpt       = NULL,
		},
		{ 0 },
	};

	if (parseArgs(argc, argv, &arguments->common, options) != kCommonConstantReturnTypeSuccess)
	{
		fprintf(stderr, "Error: Parsing command line arguments failed.\n");
		printUsage();

		return kCommonConstantReturnTypeError;
	}

	if (arguments->common.isHelpEnabled)
	{
		printUsage();

		exit(EXIT_SUCCESS);
	}

	/*
	 *	If no output is selected, set `outputSelect` to `kOutputDistributionIndexMax`.
	 *	This triggers the demo to compute all outputs.
	 */
	if (!arguments->common.isOutputSelected)
	{
		arguments->common.outputSelect = kOutputDistributionIndexMax;
	}

	/*
	 *	When `outputSelect` is set to `kOutputDistributionIndexMax`, we cannot be
	 *	in Monte Carlo mode.
	 */
	if (arguments->common.outputSelect == kOutputDistributionIndexMax)
	{
		if (arguments->common.isMonteCarloMode)
		{
			fprintf(stderr, "Error: Please select a single output when in Monte Carlo mode.\n");

			return kCommonConstantReturnTypeError;
		}
	}
	/*
	 *	Selected output can never be greater than `kOutputDistributionIndexMax`.
	 */
	else if (arguments->common.outputSelect > kOutputDistributionIndexMax)
	{
		fprintf(stderr, "Error: Wrong output selection.\n");

		return kCommonConstantReturnTypeError;
	}

	/*
	 *	Monte Carlo mode does not support input from file.
	 */
	if ((arguments->common.isMonteCarloMode) && (arguments->common.isInputFromFileEnabled))
	{
		fprintf(stderr, "Error: Monte Carlo mode does not support input from file.\n");

		return kCommonConstantReturnTypeError;
	}

	arguments->kernelParameters.isInputFromFileEnabled = arguments->common.isInputFromFileEnabled;

	if (arguments->common.isVerbose)
	{
		fprintf(stderr, "Warning: Verbose mode not supported. Continuing in non-verbose mode.\n");
	}

	/*
	 *	A measurement given on the command line is a certain value in centimetres.
	 */
	for (size_t ii = 0; ii < kInputDistributionIndexMax; ii++)
	{
		if (inputVariableArgs[ii] != NULL)
		{
			float inputVariable;

			if (parseFloatChecked(inputVariableArgs[ii], &inputVariable) != kCommonConstantReturnTypeSuccess)
			{
				fprintf(stderr, "Error: The %s must be a real number.\n", kInputVariableNames[ii]);
				printUsage();

				return kCommonConstantReturnTypeError;
			}

			if (inputVariable <= 0.0f)
			{
				fprintf(stderr, "Error: The %s must be positive.\n", kInputVariableNames[ii]);
				printUsage();

				return kCommonConstantReturnTypeError;
			}

			arguments->kernelParameters.inputVariables[ii]      = inputVariable;
			arguments->kernelParameters.isInputVariableSet[ii]  = true;
		}
	}

	return kCommonConstantReturnTypeSuccess;
}

/**
 *	@brief	Populate a `JSONVariable` struct with single-precision values.
 *
 *	@param	jsonVariable			: Pointer to the `JSONVariable` struct to populate.
 *	@param	outputVariableValues		: The values of the output variable.
 *	@param	outputVariableDescription	: Description of the output variable.
 *	@param	outputSelect			: Index of the output variable.
 *	@param	numberOfOutputVariableValues	: The number of values in `outputVariableValues`.
 */
static void
populateFloatJSONVariableStruct(
	JSONVariable *  jsonVariable,
	float *         outputVariableValues,
	const char *    outputVariableDescription,
	size_t          outputSelect,
	size_t          numberOfOutputVariableValues)
{
	snprintf(jsonVariable->variableSymbol, kCommonConstantMaxCharsPerJSONVariableSymbol, "outputVariables[%zu]", outputSelect);
	snprintf(jsonVariable->variableDescription, kCommonConstantMaxCharsPerJSONVariableDescription, "%s", outputVariableDescription);
	jsonVariable->values    = (JSONVariablePointer){ .asFloat = outputVariableValues };
	jsonVariable->type      = kJSONVariableTypeFloat;
	jsonVariable->size      = numberOfOutputVariableValues;

	return;
}

void
printJSONFormattedFloatOutput(
	CommandLineArguments *  arguments,
	float *                 outputVariables,
	const char *            outputVariableDescriptions[kOutputDistributionIndexMax],
	float *                 monteCarloOutputSamples,
	const char *            description)
{
	JSONVariable    jsonVariables[kOutputDistributionIndexMax];
	size_t          outputSelectLowerBound;
	size_t          outputSelectUpperBound;

	determineIndexRangeOfSelectedOutputs(
		&arguments->common,
		kOutputDistributionIndexMax,
		&outputSelectLowerBound,
		&outputSelectUpperBound
	);

	for (size_t outputSelect = outputSelectLowerBound; outputSelect < outputSelectUpperBound; outputSelect++)
	{
		/*
		 *	If in Monte Carlo mode, `pointerToOutputVariable` points to the beginning of the `monteCarloOutputSamples` array.
		 *	In this case, `arguments->common.numberOfMonteCarloIterations` is the length of the `monteCarloOutputSamples` array.
		 *	Else, it points to the entry of the `outputVariables` to be used.
		 *	In this case, `arguments->common.numberOfMonteCarloIterations` equals 1.
		 */
		float * pointerToOutputVariable = arguments->common.isMonteCarloMode ? monteCarloOutputSamples : &outputVariables[outputSelect];

		populateFloatJSONVariableStruct(
			&jsonVariables[outputSelect],
			pointerToOutputVariable,
			outputVariableDescriptions[outputSelect],
			outputSelect,
			arguments->common.numberOfMonteCarloIterations
		);
	}

	printJSONVariables(
		&jsonVariables[outputSelectLowerBound],
		outputSelectUpperBound - outputSelectLowerBound,
		description
	);

	return;
}

void
printHumanConsumableFloatOutput(
	CommandLineArguments *  arguments,
	float *                 outputVariables,
	const char *            outputVariableNames[kOutputDistributionIndexMax],
	const char *            outputVariableDescriptions[kOutputDistributionIndexMax],
	float *                 monteCarloOutputSamples)
{
	size_t  outputSelectLowerBound;
	size_t  outputSelectUpperBound;

	determineIndexRangeOfSelectedOutputs(
		&arguments->common,
		kOutputDistributionIndexMax,
		&outputSelectLowerBound,
		&outputSelectUpperBound
	);

	for (size_t outputSelect = outputSelectLowerBound; outputSelect < outputSelectUpperBound; outputSelect++)
	{
		if (arguments->common.isMonteCarloMode)
		{
			MeanAndVariance stats = calculateMeanAndVarianceOfFloatSamples(
				monteCarloOutputSamples,
				arguments->common.numberOfMonteCarloIterations
			);
			float   sampleMin   = monteCarloOutputSamples[0];
			float   sampleMax   = monteCarloOutputSamples[0];

			for (size_t ii = 1; ii < arguments->common.numberOfMonteCarloIterations; ii++)
			{
				if (monteCarloOutputSamples[ii] < sampleMin)
				{
					sampleMin = monteCarloOutputSamples[ii];
				}

				if (monteCarloOutputSamples[ii] > sampleMax)
				{
					sampleMax = monteCarloOutputSamples[ii];
				}
			}

			printf("%s (%s):\n", outputVariableDescriptions[outputSelect], outputVariableNames[outputSelect]);
			printf("  Mean:     %e\n", stats.mean);
			printf("  Variance: %e\n", stats.variance);
			printf("  Min:      %e\n", sampleMin);
			printf("  Max:      %e\n", sampleMax);
		}
		else
		{
			printf("%s (%s): %f\n", outputVariableDescriptions[outputSelect], outputVariableNames[outputSelect], outputVariables[outputSelect]);
		}
	}

	return;
}
