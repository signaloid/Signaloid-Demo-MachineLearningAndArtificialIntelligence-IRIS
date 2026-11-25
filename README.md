[<img src="https://assets.signaloid.io/add-to-signaloid-cloud-logo-dark-latest.png#gh-dark-mode-only" alt="[Add to signaloid.io]" height="30">](https://signaloid.io/repositories?connect=https://github.com/signaloid/Signaloid-Demo-MachineLearningAndArtificialIntelligence-IRIS#gh-dark-mode-only)
[<img src="https://assets.signaloid.io/add-to-signaloid-cloud-logo-light-latest.png#gh-light-mode-only" alt="[Add to signaloid.io]" height="30">](https://signaloid.io/repositories?connect=https://github.com/signaloid/Signaloid-Demo-MachineLearningAndArtificialIntelligence-IRIS#gh-light-mode-only)


# Iris Flower Classification with a Neural Network and Measurement Distributions

This application classifies an iris flower from four measurements of its
sepals and petals, using a small multilayer perceptron (MLP) trained on the
Iris flower dataset. Each measurement is a distribution of values, and the application
propagates the distributions through the network with Signaloid's distribution
enabled arithmetic (UxHw) as an alternative to traditional Monte Carlo
sampling. The network is evaluated either from its ONNX graph, compiled by
onnx-mlir (which the UxHw SDK ships), or
from a plain C port with the trained weights embedded in the source, and a
build-time switch selects between the two. The
repository supports a direct comparison between traditional Monte Carlo
sampling and Signaloid's single-pass distribution enabled computation on the
Signaloid Cloud Compute Engine (SCCE).



## Cloning the repository

```bash
git clone --recursive https://github.com/signaloid/Signaloid-Demo-MachineLearningAndArtificialIntelligence-IRIS.git
```

To update all submodules:
```bash
git pull --recurse-submodules
git submodule update --remote --recursive
```

If you forgot to clone with `--recursive`:
```bash
git submodule update --init --recursive
```


## Quickstart

### Native build and run
```bash
make local-build              # Build the executable (ONNX kernel, needs onnx-mlir: the UxHw SDK's or your own)
make USE_ONNX=0 local-build   # Build the plain C kernel instead, no SDK or onnx-mlir needed
make local-run                # Build and run all three outputs with timing

# Run individual outputs:
./demo-native-mc -M 10000 -S 1 -T              # Versicolor probability, 10000 MC samples and timing
./demo-native-mc -S 3                          # Every output, UxHw kernel (natively one random sample)
./demo-native-mc -l 6.2 -w 2.2 -L 4.5 -W 1.5   # Fixed measurements, no uncertainty
./demo-native-mc -M 10000 -S 2 -j              # Virginica probability, JSON output
```

The native build uses gcc by default. Clang is also supported. To build with clang, run
```
make local-build CC=clang
```

## Overview

### For the non-specialist
A botanist measures the sepals and petals of a flower with a ruler and asks
the model which of three species of iris it is. The model answers with a
probability for each species. A ruler is good to about a millimetre, so each
measurement is really a small range of values, and a flower that sits between
two species can tip either way within that range. Today the model is given one
number per measurement and answers with one probability per species, as if the
ruler were perfect. With distribution enabled arithmetic, the model is given the whole
range of each measurement and answers with the whole range of each probability.
The answer then says not only which species is most likely but also how much
the ruler's limits could change it.

### Technical overview
The model is a 4 → 16 → 3 multilayer perceptron with a ReLU hidden layer and a
SoftMax output, trained with full-batch gradient descent on the Iris flower
dataset of Fisher (1936). The standardisation of the training data is folded
into the first layer, so the model takes raw centimetres. In traditional Monte
Carlo mode (`-M N`), the application draws N independent samples of the four
measurements, evaluates the network on each, and reports the mean, variance,
minimum and maximum of the selected probability. In UxHw single-shot mode (no
`-M`, on SCCE), each measurement is set to its full distribution once and the
network is evaluated in a single pass. The hidden layer, the ReLU, the SoftMax
and its final division all operate on distributions, so each probability is
itself a distribution. The kernel is plain floating-point arithmetic with no
branch on a value, which is what lets the same C evaluate on a conventional
processor and on a Signaloid core.


## The model

The inputs are the four measurements of the flower, in centimetres, in the
order the model takes them. The defaults describe a flower that the model is
least sure about, on the boundary between versicolor and virginica, which is
where the spread of a measurement visibly moves the output.

| Input | Option | Default |
|-------|--------|---------|
| Sepal length | `-l`, `--sepal-length` | 6.2 cm |
| Sepal width | `-w`, `--sepal-width` | 2.2 cm |
| Petal length | `-L`, `--petal-length` | 4.5 cm |
| Petal width | `-W`, `--petal-width` | 1.5 cm |

The outputs are the SoftMax probabilities of the three species.

| `-S` | Name | Description |
|------|------|-------------|
| 0 | setosa | Probability that the flower is Iris setosa |
| 1 | versicolor | Probability that the flower is Iris versicolor |
| 2 | virginica | Probability that the flower is Iris virginica |
| 3 | All outputs | Every output above (not in Monte Carlo mode) |

### Two kernels
`USE_ONNX` in `src/config.mk` selects how the network is evaluated. Both the
native Makefile and the Signaloid build read that file, so the choice applies
to every build, and it can be overridden on the command line or in the
environment.

| `USE_ONNX` | Kernel | Model | Needs |
|---|---|---|---|
| 1 (default) | `src/kernel-onnx.c` | `model_iris.onnx`, compiled by onnx-mlir and called through the ONNX-MLIR runtime | onnx-mlir: the UxHw SDK's, at `PATH_TO_UXHW_SDK`, or your own, at `ONNX_MLIR_INSTALL` |
| 0 | `src/kernel.c` | The weights in `src/iris-modelWeights.h`, in plain C | GCC and GSL only |

The two give the same probabilities to float rounding. The ONNX kernel runs
the graph exactly as the firmware does. The C kernel is arithmetic that is easy to audit
and is what the CI native job builds, since the runner has no SDK.

The C kernel's weights are in `src/iris-modelWeights.h`, generated from
`models/model_iris.onnx` by `scripts/extract_onnx_weights.py`. The model can
be retrained with `scripts/gen_mlp_iris_onnx.py`, with other hidden layer
widths and depths, and the header regenerated:
```bash
make gen-model      # Retrain and write models/model_iris.onnx
make gen-weights    # Regenerate src/iris-modelWeights.h from it
```
See [`models/README.md`](models/README.md) and [`scripts/README.md`](scripts/README.md) for the details.


## Input distributions

Each measurement comes from one of three places.

1. **A CSV file**, given with `-i inputs/input.csv`. Each column holds samples
   of one measurement, from which the input distribution is built. See
   [`inputs/README.md`](inputs/README.md). Monte Carlo mode does not support
   input from file.
2. **A fixed value**, given with `-l`, `-w`, `-L`, or `-W`. That measurement
   is then certain. With all four given, the outputs are certain too.
3. **The default**, a uniform distribution within ±0.1 cm of the default
   value in the table above. That is a measurement with a ruler good to a
   millimetre. It is built with `UxHwFloatUniformDist`.

On a native build, the UxHw calls return one random sample, so UxHw mode
yields one set of probabilities per run and only Monte Carlo mode reports
a spread.


## Building and running

### Prerequisites (native build)
- GCC with C11 support
- GSL (GNU Scientific Library): `sudo apt install libgsl-dev`
- onnx-mlir, for the default ONNX kernel. The UxHw SDK ships it, so with
  the SDK nothing else is needed but protobuf 3.19.x. Without the SDK you
  have to supply your own onnx-mlir installation. Or build with
  `USE_ONNX=0`, which needs neither. See
  [Building with the ONNX kernel](#building-with-the-onnx-kernel).

### Native build and run
```bash
make local-build              # Build the executable (ONNX kernel, needs onnx-mlir: the UxHw SDK's or your own)
make USE_ONNX=0 local-build   # Build the plain C kernel instead, no SDK or onnx-mlir needed
make local-run                # Build and run all three outputs with -M 10000

# Run individual outputs:
./demo-native-mc -M 10000 -S 0 -T    # Setosa with 10000 MC samples and timing
./demo-native-mc -S 1                # UxHw kernel (natively one random sample)
./demo-native-mc -S 3                # Every output, UxHw kernel
./demo-native-mc -M 10000 -S 1 -j    # JSON output
./demo-native-mc -i inputs/input.csv # Inputs from the sample CSV file
```

The native build uses gcc by default. Clang is also supported. To build with clang, run
```
make local-build CC=clang
```

### Building with the ONNX kernel
`USE_ONNX=1`, the default, compiles `model_iris.onnx` with onnx-mlir and
links the ONNX-MLIR runtime. The build needs an onnx-mlir installation with
three files:

| File | Used for |
|---|---|
| `bin/onnx-mlir` | Compiling `model_iris.onnx` to an object file |
| `include/OnnxMlirRuntime.h` | Compiling `src/kernel-onnx.c` |
| `lib/libcruntime.a` | The runtime, linked into `demo-native-mc` |

Where it comes from depends on whether you have the UxHw SDK.

- **With the UxHw SDK**, you do not need to install onnx-mlir. The SDK ships
  it in `installation-files/llvm_install`, and the build finds it there from
  `PATH_TO_UXHW_SDK`.
- **Without the UxHw SDK**, you have to supply your own onnx-mlir, built from
  [onnx/onnx-mlir](https://github.com/onnx/onnx-mlir) or installed some other
  way, and point `ONNX_MLIR_INSTALL` at the directory that holds `bin`,
  `include` and `lib`. If you have neither, build the plain C kernel with
  `USE_ONNX=0`. It gives the same probabilities to float rounding.

Only building needs onnx-mlir. The finished `demo-native-mc` links the
runtime statically and needs only GSL, so it runs, Monte Carlo mode
included, on a machine with no SDK and no onnx-mlir.

#### With the UxHw SDK
`PATH_TO_UXHW_SDK` defaults to `/opt/project-yoshi-sdk`. If the SDK is
installed under a versioned name, pass its path:
```bash
make clean   # Remove objects of a USE_ONNX=0 build first
PATH_TO_UXHW_SDK=/opt/project-yoshi-sdk-8.5.1 make local-build
./demo-native-mc -M 10000 -S 0
```

The SDK's onnx-mlir and ONNX libraries link `libprotobuf.so.30`, the library
of protobuf 3.19.x, which the SDK does not ship. Ubuntu 22.04 packages only
protobuf 3.12 (`libprotobuf.so.23`), which lacks symbols they need and
cannot stand in for it. Without protobuf 3.19, the build stops with:
```
onnx-mlir: error while loading shared libraries: libprotobuf.so.30: cannot open shared object file: No such file or directory
```
Check whether the SDK's onnx-mlir finds it:
```bash
SDK=/opt/project-yoshi-sdk-8.5.1
LD_LIBRARY_PATH=$SDK/installation-files/llvm_install/lib \
    $SDK/installation-files/llvm_install/bin/onnx-mlir --version
```
If it does not, build protobuf 3.19 from its release source:
```bash
curl -LO https://github.com/protocolbuffers/protobuf/releases/download/v3.19.6/protobuf-cpp-3.19.6.tar.gz
tar xzf protobuf-cpp-3.19.6.tar.gz && cd protobuf-3.19.6
./configure --prefix=/usr/local --disable-static   # or a prefix in your home directory
make -j8 && sudo make install && sudo ldconfig
```
With a prefix outside the loader's search path, add its `lib` directory to
`LD_LIBRARY_PATH` instead of running `ldconfig`. Both makefiles keep the
`LD_LIBRARY_PATH` you set when they run onnx-mlir.

#### Without the UxHw SDK
Point `ONNX_MLIR_INSTALL` at your own onnx-mlir installation:
```bash
make clean
ONNX_MLIR_INSTALL=/path/to/onnx-mlir-install make local-build
./demo-native-mc -M 10000 -S 0
```
The build puts `$ONNX_MLIR_INSTALL/lib` on the loader path when it runs your
onnx-mlir. Libraries it links from elsewhere, such as its protobuf, have to
be on `LD_LIBRARY_PATH` or the system path. If the installation lacks one of
the three files, `make` stops and says so before building.

`make clean` matters when switching kernels: the objects of the other kernel
are otherwise left in `build/`.


### Command-line options
```
Common options:
  -S <index>       Select output (0-2, see table above). 3, or no -S,
                   computes all outputs and is not allowed in Monte Carlo mode
  -M <iterations>  Monte Carlo mode with N samples. Without -M the UxHw
                   kernel runs once
  -i <path>        Read samples of the four measurements from a CSV file
  -o <path>        Write the outputs to a CSV file
  -T               Enable timing
  -j               JSON output mode
  -v               Verbose (accepted but not supported by this demo)
  -h               Help

Demo-specific options:
  -l, --sepal-length <cm>   Fixed sepal length (Default: Uniform(6.1, 6.3))
  -w, --sepal-width <cm>    Fixed sepal width (Default: Uniform(2.1, 2.3))
  -L, --petal-length <cm>   Fixed petal length (Default: Uniform(4.4, 4.6))
  -W, --petal-width <cm>    Fixed petal width (Default: Uniform(1.4, 1.6))
```

### Example output
With every measurement fixed, the outputs are the reference probabilities of
the ONNX model:
```
$ ./demo-native-mc -l 6.2 -w 2.2 -L 4.5 -W 1.5
Probability that the flower is Iris setosa (setosa): 0.000102
Probability that the flower is Iris versicolor (versicolor): 0.509128
Probability that the flower is Iris virginica (virginica): 0.490770
```
With the default spread of ±0.1 cm on every measurement, the versicolor
probability spreads over most of the unit interval:
```
$ ./demo-native-mc -M 10000 -S 1
Probability that the flower is Iris versicolor (versicolor):
  Mean:     5.045829e-01
  Variance: 3.939030e-02
  Min:      7.441430e-02
  Max:      9.343532e-01
```


## Architecture

### Execution modes
Both kernel files define two entry points, which evaluate the same network.
`main.c` calls `calculateOutputMonteCarlo()` in Monte Carlo mode and
`calculateOutputUxHw()` otherwise, passing both a `KernelParameters` with the
measurements given on the command line or, with `-i`, read from the CSV file
before timing starts. Both entry points set the four measurements with
`setInputVariables()` in `kernel-inputs.c`, from those values or the UxHw API:
the UxHw entry point once, the Monte Carlo entry point on each iteration.

- **Monte Carlo mode** (`-M N`): on each of N iterations the compatibility layer backs the UxHw calls with GSL and returns a fresh sample of every measurement. `calculateOutputMonteCarlo()` records the selected output per iteration, `main.c` saves the samples to `data.out`, and the print routines report their statistics.
- **UxHw single-shot mode** (no `-M`): one call. On SCCE every measurement is a full distribution, and so is every output.

### Module flow
```
main.c (calculateOutputUxHw() or calculateOutputMonteCarlo())
  -> kernel-onnx.c   (USE_ONNX=1: run_main_graph() from model_iris.onnx, via the ONNX-MLIR runtime)
  -> kernel.c        (USE_ONNX=0: fully connected layer, ReLU, fully connected layer, SoftMax,
                      over the layer table and weights in iris-modelWeights.h)
    -> outputVariables (utilities.c printing, data.out in Monte Carlo mode)
```

The C kernel walks the layer table in `iris-modelWeights.h`, so a retrained
model with more or wider hidden layers needs no change to the C. The ReLU is
`fmaxf` rather than a comparison, so that a distributional value is clamped
as a whole rather than branched on. The SoftMax subtracts no maximum from the
logits, because those stay within about ±25 over the range of the Iris
dataset, far from where `expf` overflows.

### Dependency handling
The code makes no independence calls and leaves every dependency to the
core. The hidden units feed every output, and the SoftMax divides the
exponential of each logit by the sum of all three, so the three probabilities
are correlated with each other and each one with its own denominator. On a
core that tracks dependencies, the three probabilities sum to one. On a core
that treats the operands of the division as independent, the spread of each
probability is overstated.

### Signaloid core configuration
`signaloid.yaml` asks for a C0Pro core with the Mercury microarchitecture,
advanced dependency tracking, and 32-bit precision, which matches the `float`
arithmetic of the kernel. It traces `outputVariables` in `main.c` and maps
each `-S` index to a benchmarking variable. The Cloud build includes
`src/config.mk`, so it uses the kernel that `USE_ONNX` selects there. Both
kernels have been built and benchmarked on Mercury with a local UxHw SDK
8.5.1. The Cloud build has not been exercised from this repository yet.


## References

1. **Fisher, R. A.** (1936). "The use of multiple measurements in taxonomic problems." *Annals of Eugenics*, 7(2), 179--188. DOI: [10.1111/j.1469-1809.1936.tb02137.x](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x). The paper that introduced the Iris flower dataset.

2. **UCI Machine Learning Repository.** *Iris*. [archive.ics.uci.edu/dataset/53/iris](https://archive.ics.uci.edu/dataset/53/iris). The copy of the dataset the training script embeds.

3. **Tsoutsouras, V., Kaparounakis, O., Bilgin, B., Samarakoon, C., Meech, J., Heck, J., and Stanley-Marbell, P.** (2021). "The Laplace Microarchitecture for Tracking Data Uncertainty and Its Implementation in a RISC-V Processor." In *MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture*, pp. 1254--1269. ACM. DOI: [10.1145/3466752.3480131](https://doi.org/10.1145/3466752.3480131). The foundational paper for Signaloid's technology.

4. **Signaloid.** *UxHw API Documentation*. [docs.signaloid.io/docs/uxhw-api](https://docs.signaloid.io/docs/uxhw-api/). Documents `UxHwFloatUniformDist` and the other distribution constructors the demo uses.

5. **ONNX.** *Open Neural Network Exchange*. [onnx.ai](https://onnx.ai/). The format `models/model_iris.onnx` is stored in.
