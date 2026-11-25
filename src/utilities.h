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

#include <stdlib.h>
#include <stdbool.h>
#include <inttypes.h>
#include "common.h"
#include "kernel.h"

typedef struct
{
	CommonCommandLineArguments  common;
	KernelParameters            kernelParameters;
} CommandLineArguments;

/**
 *	@brief	Print out command line usage.
 */
void
printUsage(void);

/**
 *	@brief	Get command line arguments.
 *
 *	@param	argc		: argument count from `main()`.
 *	@param	argv		: argument vector from `main()`.
 *	@param	arguments	: Pointer to struct to store arguments.
 *	@return			: `kCommonConstantReturnTypeSuccess` if successful, else `kCommonConstantReturnTypeError`.
 */
CommonConstantReturnType
getCommandLineArguments(int argc, char *  argv[], CommandLineArguments *  arguments);

/**
 *	@brief	Print the selected single-precision output variables in JSON format.
 *		This is the `float` counterpart of `printJSONFormattedOutput()` in `common.c`.
 *
 *	@param	arguments			: Pointer to command line arguments struct.
 *	@param	outputVariables			: The output variables.
 *	@param	outputVariableDescriptions	: Descriptions of the output variables.
 *	@param	monteCarloOutputSamples		: Monte Carlo output samples of the selected output,
 *						  used instead of `outputVariables` in Monte Carlo mode.
 *	@param	description			: Description of the JSON output.
 */
void
printJSONFormattedFloatOutput(
	CommandLineArguments *  arguments,
	float *                 outputVariables,
	const char *            outputVariableDescriptions[kOutputDistributionIndexMax],
	float *                 monteCarloOutputSamples,
	const char *            description);

/**
 *	@brief	Print the selected single-precision output variables in human-consumable form.
 *		This is the `float` counterpart of `printHumanConsumableOutput()` in `common.c`.
 *
 *	@param	arguments			: Pointer to command line arguments struct.
 *	@param	outputVariables			: The output variables.
 *	@param	outputVariableNames		: Names of the output variables.
 *	@param	outputVariableDescriptions	: Descriptions of the output variables.
 *	@param	monteCarloOutputSamples		: Monte Carlo output samples of the selected output,
 *						  used instead of `outputVariables` in Monte Carlo mode.
 */
void
printHumanConsumableFloatOutput(
	CommandLineArguments *  arguments,
	float *                 outputVariables,
	const char *            outputVariableNames[kOutputDistributionIndexMax],
	const char *            outputVariableDescriptions[kOutputDistributionIndexMax],
	float *                 monteCarloOutputSamples);
