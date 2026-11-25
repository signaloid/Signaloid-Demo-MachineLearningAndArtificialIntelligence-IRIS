"""
Authored 2026, Michael Selby.

Copyright (c) 2026, Signaloid.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

"""
This script trains an MLP-type ONNX model on the Iris flower dataset.

Its output values are ones you can audit: the inputs are the four physical
measurements of an iris flower in centimetres, and the three outputs are the
SoftMax probabilities of the species `setosa`, `versicolor` and `virginica`.

The graph structure is the conventional one -- a MatMul/Add pair per
Fully-Connected layer, a ReLU after each hidden layer, and a SoftMax on the
output -- so the generated model drops straight into the Signaloid SoC
application. Note that no ReLU is emitted on the *output* layer, before the
SoftMax: it would clamp the negative logits of a trained model to zero and
corrupt the probabilities.

Training runs on the embedded copy of the dataset with plain full-batch
gradient descent implemented in NumPy, so this script needs no machine-learning
framework and no network access, and a given seed always yields the same model.

The standardisation the training uses is folded into the first layer, so the
model consumes raw centimetres:

    W' = W / sigma        b' = b - (mu / sigma) . W

That keeps the model auditable end to end. You pass the measurements a botanist
would actually write down, and the uncertainty in those measurements is
expressible directly on the host command line, e.g. a petal length of 4.9 cm
measured with a ruler good to a millimetre is `"4.9(1)"`.

The script saves the ONNX model, generates the C header file for the Signaloid
SoC application, and prints a table of held-out samples with their reference
probabilities, so you have ground truth to compare the compute module output
against.
"""


import argparse
import pathlib
import re

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


DEFAULT_MODEL_FILENAME = "model_iris.onnx"
DEFAULT_HEADER_FILENAME = "onnx_model_iris_constants.h"

# The size of the distributional representation.
# Used to estimate the needed memory.
DEFAULT_REPRESENTATION_SIZE = 8

# The width of each hidden Fully-Connected layer. The input width (4) and the
# output width (3) are fixed by the dataset.
DEFAULT_HIDDEN_SIZES = [16]

DEFAULT_SEED = 20260809
DEFAULT_ITERATIONS = 4000
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_WEIGHT_DECAY = 1e-4

# Held-out samples per class, drawn stratified so that the test set covers all
# three species evenly.
DEFAULT_TEST_PER_CLASS = 10

FEATURE_NAMES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def _relu(pre: np.ndarray) -> np.ndarray:
    return np.maximum(pre, 0)


def _relu_gradient(pre: np.ndarray) -> np.ndarray:
    return (pre > 0).astype(pre.dtype)


def _softplus(pre: np.ndarray) -> np.ndarray:
    # log(1 + exp(pre)), via logaddexp so that a large `pre` does not overflow.
    return np.logaddexp(0.0, pre)


def _softplus_gradient(pre: np.ndarray) -> np.ndarray:
    # The derivative of softplus is the logistic function. Written this way it
    # does not overflow for a large negative `pre` either.
    return np.exp(-np.logaddexp(0.0, -pre))


def _softmax(logits: np.ndarray) -> np.ndarray:
    # Subtract the row maximum before exponentiating, for numerical stability.
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


# The hidden-layer activation functions this script can train and emit. Each
# entry is the ONNX operator, the function itself, and its derivative with
# respect to the pre-activation.
ACTIVATIONS = {
    "relu": ("Relu", _relu, _relu_gradient),
    "softplus": ("Softplus", _softplus, _softplus_gradient),
}

DEFAULT_ACTIVATION = "relu"

# The output-layer activations this script can emit.
#
# Training always minimizes the SoftMax cross-entropy of the logits, whichever
# of these is chosen. That is deliberate: SoftPlus is strictly increasing, so
# `argmax(softplus(z)) == argmax(z) == argmax(softmax(z))`, which means the two
# output activations classify identically from the same weights and there is
# nothing to train differently. What changes is only what the model *reports*.
# A SoftMax output is a probability distribution over the species, summing to
# one; a SoftPlus output is an unbounded positive score per species that does
# not sum to anything in particular.
OUTPUT_ACTIVATIONS = {
    "softmax": ("Softmax", _softmax),
    "softplus": ("Softplus", _softplus),
}

DEFAULT_OUTPUT_ACTIVATION = "softmax"

# The SoftMax temperature. `softmax(z / T)` flattens towards the uniform
# distribution as T grows and sharpens towards a one-hot vector as T falls.
#
# The temperature is a dilation of the logits, and the logits are an affine
# function of the last hidden layer, so `softmax((W h + b) / T)` is exactly
# `softmax((W / T) h + b / T)`. It is therefore folded into the output layer
# rather than emitted as an operator: the graph is unchanged, and there is
# nothing extra for the compiler to lower. Because a dilation by a positive
# scalar cannot reorder the logits, the predicted species and the accuracy are
# the same at every temperature.
DEFAULT_TEMPERATURE = 1.0

IRIS_INPUT_SIZE = len(FEATURE_NAMES)
IRIS_OUTPUT_SIZE = len(CLASS_NAMES)

# The Iris flower dataset of R. A. Fisher (1936), as distributed by the UCI
# Machine Learning Repository. Each row is
# `sepal length,sepal width,petal length,petal width,class`, with the class
# index into CLASS_NAMES, and all four measurements in centimetres.
#
# This is the UCI copy, which is also what `sklearn.datasets.load_iris`
# returns. It differs from Fisher's original paper in two samples (the 35th and
# the 38th); the UCI values are kept here so that the model reproduces what
# every other tool trained on this dataset sees.
#
# `load_dataset()` below verifies this table against the published summary
# statistics of the dataset before training on it.
IRIS_CSV = """\
5.1,3.5,1.4,0.2,0
4.9,3,1.4,0.2,0
4.7,3.2,1.3,0.2,0
4.6,3.1,1.5,0.2,0
5,3.6,1.4,0.2,0
5.4,3.9,1.7,0.4,0
4.6,3.4,1.4,0.3,0
5,3.4,1.5,0.2,0
4.4,2.9,1.4,0.2,0
4.9,3.1,1.5,0.1,0
5.4,3.7,1.5,0.2,0
4.8,3.4,1.6,0.2,0
4.8,3,1.4,0.1,0
4.3,3,1.1,0.1,0
5.8,4,1.2,0.2,0
5.7,4.4,1.5,0.4,0
5.4,3.9,1.3,0.4,0
5.1,3.5,1.4,0.3,0
5.7,3.8,1.7,0.3,0
5.1,3.8,1.5,0.3,0
5.4,3.4,1.7,0.2,0
5.1,3.7,1.5,0.4,0
4.6,3.6,1,0.2,0
5.1,3.3,1.7,0.5,0
4.8,3.4,1.9,0.2,0
5,3,1.6,0.2,0
5,3.4,1.6,0.4,0
5.2,3.5,1.5,0.2,0
5.2,3.4,1.4,0.2,0
4.7,3.2,1.6,0.2,0
4.8,3.1,1.6,0.2,0
5.4,3.4,1.5,0.4,0
5.2,4.1,1.5,0.1,0
5.5,4.2,1.4,0.2,0
4.9,3.1,1.5,0.2,0
5,3.2,1.2,0.2,0
5.5,3.5,1.3,0.2,0
4.9,3.6,1.4,0.1,0
4.4,3,1.3,0.2,0
5.1,3.4,1.5,0.2,0
5,3.5,1.3,0.3,0
4.5,2.3,1.3,0.3,0
4.4,3.2,1.3,0.2,0
5,3.5,1.6,0.6,0
5.1,3.8,1.9,0.4,0
4.8,3,1.4,0.3,0
5.1,3.8,1.6,0.2,0
4.6,3.2,1.4,0.2,0
5.3,3.7,1.5,0.2,0
5,3.3,1.4,0.2,0
7,3.2,4.7,1.4,1
6.4,3.2,4.5,1.5,1
6.9,3.1,4.9,1.5,1
5.5,2.3,4,1.3,1
6.5,2.8,4.6,1.5,1
5.7,2.8,4.5,1.3,1
6.3,3.3,4.7,1.6,1
4.9,2.4,3.3,1,1
6.6,2.9,4.6,1.3,1
5.2,2.7,3.9,1.4,1
5,2,3.5,1,1
5.9,3,4.2,1.5,1
6,2.2,4,1,1
6.1,2.9,4.7,1.4,1
5.6,2.9,3.6,1.3,1
6.7,3.1,4.4,1.4,1
5.6,3,4.5,1.5,1
5.8,2.7,4.1,1,1
6.2,2.2,4.5,1.5,1
5.6,2.5,3.9,1.1,1
5.9,3.2,4.8,1.8,1
6.1,2.8,4,1.3,1
6.3,2.5,4.9,1.5,1
6.1,2.8,4.7,1.2,1
6.4,2.9,4.3,1.3,1
6.6,3,4.4,1.4,1
6.8,2.8,4.8,1.4,1
6.7,3,5,1.7,1
6,2.9,4.5,1.5,1
5.7,2.6,3.5,1,1
5.5,2.4,3.8,1.1,1
5.5,2.4,3.7,1,1
5.8,2.7,3.9,1.2,1
6,2.7,5.1,1.6,1
5.4,3,4.5,1.5,1
6,3.4,4.5,1.6,1
6.7,3.1,4.7,1.5,1
6.3,2.3,4.4,1.3,1
5.6,3,4.1,1.3,1
5.5,2.5,4,1.3,1
5.5,2.6,4.4,1.2,1
6.1,3,4.6,1.4,1
5.8,2.6,4,1.2,1
5,2.3,3.3,1,1
5.6,2.7,4.2,1.3,1
5.7,3,4.2,1.2,1
5.7,2.9,4.2,1.3,1
6.2,2.9,4.3,1.3,1
5.1,2.5,3,1.1,1
5.7,2.8,4.1,1.3,1
6.3,3.3,6,2.5,2
5.8,2.7,5.1,1.9,2
7.1,3,5.9,2.1,2
6.3,2.9,5.6,1.8,2
6.5,3,5.8,2.2,2
7.6,3,6.6,2.1,2
4.9,2.5,4.5,1.7,2
7.3,2.9,6.3,1.8,2
6.7,2.5,5.8,1.8,2
7.2,3.6,6.1,2.5,2
6.5,3.2,5.1,2,2
6.4,2.7,5.3,1.9,2
6.8,3,5.5,2.1,2
5.7,2.5,5,2,2
5.8,2.8,5.1,2.4,2
6.4,3.2,5.3,2.3,2
6.5,3,5.5,1.8,2
7.7,3.8,6.7,2.2,2
7.7,2.6,6.9,2.3,2
6,2.2,5,1.5,2
6.9,3.2,5.7,2.3,2
5.6,2.8,4.9,2,2
7.7,2.8,6.7,2,2
6.3,2.7,4.9,1.8,2
6.7,3.3,5.7,2.1,2
7.2,3.2,6,1.8,2
6.2,2.8,4.8,1.8,2
6.1,3,4.9,1.8,2
6.4,2.8,5.6,2.1,2
7.2,3,5.8,1.6,2
7.4,2.8,6.1,1.9,2
7.9,3.8,6.4,2,2
6.4,2.8,5.6,2.2,2
6.3,2.8,5.1,1.5,2
6.1,2.6,5.6,1.4,2
7.7,3,6.1,2.3,2
6.3,3.4,5.6,2.4,2
6.4,3.1,5.5,1.8,2
6,3,4.8,1.8,2
6.9,3.1,5.4,2.1,2
6.7,3.1,5.6,2.4,2
6.9,3.1,5.1,2.3,2
5.8,2.7,5.1,1.9,2
6.8,3.2,5.9,2.3,2
6.7,3.3,5.7,2.5,2
6.7,3,5.2,2.3,2
6.3,2.5,5,1.9,2
6.5,3,5.2,2,2
6.2,3.4,5.4,2.3,2
5.9,3,5.1,1.8,2
"""

# Published summary statistics of the dataset, used to verify the table above.
IRIS_REFERENCE_MEANS = [5.843333, 3.057333, 3.758000, 1.199333]
IRIS_REFERENCE_SAMPLES_PER_CLASS = 50


def load_dataset() -> tuple[np.ndarray, np.ndarray]:
    """
    Parse the embedded dataset and check it against the published statistics.

    :return: The feature matrix (150, 4) and the class-index vector (150,)
    """

    rows = [
        [float(field) for field in line.split(",")]
        for line in IRIS_CSV.strip().splitlines()
    ]
    table = np.array(rows, dtype=np.float64)

    features = table[:, :IRIS_INPUT_SIZE]
    labels = table[:, IRIS_INPUT_SIZE].astype(np.int64)

    counts = np.bincount(labels, minlength=IRIS_OUTPUT_SIZE)
    if not np.all(counts == IRIS_REFERENCE_SAMPLES_PER_CLASS):
        raise ValueError(
            f"Embedded dataset is corrupt: samples per class are {counts}, "
            f"expected {IRIS_REFERENCE_SAMPLES_PER_CLASS} of each."
        )

    if not np.allclose(features.mean(axis=0), IRIS_REFERENCE_MEANS, atol=5e-7):
        raise ValueError(
            f"Embedded dataset is corrupt: feature means are "
            f"{features.mean(axis=0)}, expected {IRIS_REFERENCE_MEANS}."
        )

    return features, labels


def split_dataset(
    features: np.ndarray,
    labels: np.ndarray,
    test_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split the dataset into a training and a held-out test set, taking the same
    number of samples of every class into the test set.

    :return: The training-set and test-set index arrays
    """

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for class_index in range(IRIS_OUTPUT_SIZE):
        class_indices = np.where(labels == class_index)[0]
        shuffled = rng.permutation(class_indices)
        test_indices.extend(shuffled[:test_per_class])
        train_indices.extend(shuffled[test_per_class:])

    return np.array(sorted(train_indices)), np.array(sorted(test_indices))


def forward(
    inputs: np.ndarray,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    activation: str = DEFAULT_ACTIVATION,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Run the MLP forward, up to and including the SoftMax of the logits. The
    chosen activation follows every hidden layer. Training always works on the
    SoftMax, whichever output activation the emitted graph carries.

    :return: The pre-activations and the activations of every hidden layer,
        the output-layer logits, and the SoftMax probabilities of those logits.
        The pre-activations are returned because the activation derivatives are
        expressed in terms of them. The logits are returned because an output
        activation other than SoftMax is applied to them instead.
    """

    _, function, _ = ACTIVATIONS[activation]

    pre_activations: list[np.ndarray] = []
    activations: list[np.ndarray] = []
    layer_input = inputs

    for layer in range(len(weights) - 1):
        pre = layer_input @ weights[layer] + biases[layer]
        layer_input = function(pre)
        pre_activations.append(pre)
        activations.append(layer_input)

    logits = layer_input @ weights[-1] + biases[-1]
    probabilities = _softmax(logits)

    return pre_activations, activations, logits, probabilities


def train(
    train_inputs: np.ndarray,
    train_labels: np.ndarray,
    hidden_sizes: list[int],
    seed: int,
    iterations: int,
    learning_rate: float,
    weight_decay: float,
    activation: str = DEFAULT_ACTIVATION,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Train the MLP with full-batch gradient descent on the SoftMax
    cross-entropy loss.

    :return: The trained weight and bias matrices, one per layer
    """

    layer_sizes = [IRIS_INPUT_SIZE] + hidden_sizes + [IRIS_OUTPUT_SIZE]
    rng = np.random.default_rng(seed)

    # The initialization for the ReLU layers, Xavier for the output layer.
    weights = [
        rng.normal(
            0.0,
            np.sqrt(
                (2.0 if layer < len(layer_sizes) - 2 else 1.0)
                / layer_sizes[layer]
            ),
            (layer_sizes[layer], layer_sizes[layer + 1]),
        )
        for layer in range(len(layer_sizes) - 1)
    ]
    biases = [np.zeros(size) for size in layer_sizes[1:]]

    targets = np.eye(IRIS_OUTPUT_SIZE)[train_labels]
    sample_count = len(train_inputs)

    _, _, gradient = ACTIVATIONS[activation]

    for iteration in range(iterations):
        pre_activations, activations, _, probabilities = forward(
            train_inputs, weights, biases, activation
        )
        layer_inputs = [train_inputs] + activations

        # Gradient of the cross-entropy loss with respect to the logits.
        delta = (probabilities - targets) / sample_count

        for layer in reversed(range(len(weights))):
            weight_gradient = layer_inputs[layer].T @ delta
            weight_gradient += weight_decay * weights[layer]
            bias_gradient = delta.sum(axis=0)

            if layer > 0:
                # Backpropagate through the activation of the preceding layer.
                # For ReLU this is the same mask as `layer_inputs[layer] > 0`.
                delta = (delta @ weights[layer].T) * gradient(
                    pre_activations[layer - 1]
                )

            weights[layer] -= learning_rate * weight_gradient
            biases[layer] -= learning_rate * bias_gradient

        is_last = iteration == iterations - 1
        if iteration % max(iterations // 4, 1) == 0 or is_last:
            loss = -np.log(
                probabilities[np.arange(sample_count), train_labels] + 1e-12
            ).mean()
            accuracy = (probabilities.argmax(axis=1) == train_labels).mean()
            print(
                f"- Iteration {iteration:>5}: "
                f"loss {loss:.4f}, train accuracy {accuracy:.2%}"
            )

    return weights, biases


def fold_standardisation(
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    mean: np.ndarray,
    deviation: np.ndarray,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Fold the input standardisation into the first layer, so that the model
    takes raw measurements in centimetres rather than standardised features.

    For a first layer computing `((x - mu) / sigma) . W + b`, the equivalent
    layer on raw inputs is `x . (W / sigma) + (b - (mu / sigma) . W)`.

    :return: The folded weight and bias matrices
    """

    folded_weights = list(weights)
    folded_biases = list(biases)

    folded_weights[0] = weights[0] / deviation[:, None]
    folded_biases[0] = biases[0] - (mean / deviation) @ weights[0]

    return folded_weights, folded_biases


def fold_temperature(
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    temperature: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Fold the SoftMax temperature into the output layer, so that the graph needs
    no operator for it.

    Dividing the logits by T is the same as dividing the output layer's weights
    and bias by T, since the logits are affine in the last hidden activation.

    :return: The scaled weight and bias matrices
    """

    if not temperature > 0.0:
        raise ValueError(
            f"The temperature has to be positive, got {temperature}. A "
            f"temperature of zero would be an argmax, and a negative one "
            f"would invert the ranking of the species."
        )

    scaled_weights = list(weights)
    scaled_biases = list(biases)

    scaled_weights[-1] = weights[-1] / temperature
    scaled_biases[-1] = biases[-1] / temperature

    return scaled_weights, scaled_biases


def gen_model(
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    representation_size: int = DEFAULT_REPRESENTATION_SIZE,
    activation: str = DEFAULT_ACTIVATION,
    output_activation: str = DEFAULT_OUTPUT_ACTIVATION,
    temperature: float = DEFAULT_TEMPERATURE,
) -> onnx.ModelProto:
    """
    Build the ONNX graph around the trained parameters. The node and
    initializer naming follows the convention the Signaloid SoC application
    expects, so it needs no change beyond its generated constants header.
    """

    activation_op, _, _ = ACTIVATIONS[activation]
    output_op, _ = OUTPUT_ACTIVATIONS[output_activation]

    layer_sizes = [weights[0].shape[0]] + [
        weight.shape[1] for weight in weights
    ]

    node_list: list[onnx.NodeProto] = []
    initializer: list[onnx.TensorProto] = []
    total_params: int = 0
    total_params_bytes: int = 0

    for layer in range(len(weights)):
        layer_weights = weights[layer].astype(np.float32)
        layer_biases = biases[layer].astype(np.float32).reshape(1, -1)

        initializer.append(
            onnx.numpy_helper.from_array(layer_weights, name=f"weights{layer}")
        )
        initializer.append(
            onnx.numpy_helper.from_array(layer_biases, name=f"biases{layer}")
        )

        total_params += layer_weights.size + layer_biases.size
        total_params_bytes += layer_weights.nbytes + layer_biases.nbytes

        node_list.append(
            onnx.helper.make_node(
                op_type="MatMul",
                inputs=[f"X{layer}", f"weights{layer}"],
                outputs=[f"MatMul_output{layer}"],
            )
        )
        node_list.append(
            onnx.helper.make_node(
                op_type="Add",
                inputs=[f"MatMul_output{layer}", f"biases{layer}"],
                outputs=[f"Add_output{layer}"],
            )
        )

        # No hidden-layer activation on the output layer: its negative logits
        # have to reach the output activation intact.
        if layer < len(weights) - 1:
            node_list.append(
                onnx.helper.make_node(
                    op_type=activation_op,
                    inputs=[f"Add_output{layer}"],
                    outputs=[f"X{layer + 1}"],
                )
            )

    node_list.append(
        onnx.helper.make_node(
            op_type=output_op,
            inputs=[f"Add_output{len(weights) - 1}"],
            outputs=["Y"],
        )
    )

    X = onnx.helper.make_tensor_value_info(
        name="X0",
        elem_type=onnx.TensorProto.FLOAT,
        shape=[1, layer_sizes[0]],
    )
    Y = onnx.helper.make_tensor_value_info(
        name="Y",
        elem_type=onnx.TensorProto.FLOAT,
        shape=[1, layer_sizes[-1]],
    )

    graph = onnx.helper.make_graph(
        nodes=node_list,
        name="iris",
        inputs=[X],
        outputs=[Y],
        initializer=initializer,
    )
    onnx_model = onnx.helper.make_model(graph)

    # Record how the model was built. The temperature in particular is folded
    # into the output layer's parameters, so without this there would be no way
    # to tell a tempered model from an untempered one by looking at it.
    for key, value in (
        ("hidden_activation", activation_op),
        ("output_activation", output_op),
        ("temperature", f"{temperature:g}"),
        ("generator", "gen_mlp_iris_onnx.py"),
    ):
        entry = onnx_model.metadata_props.add()
        entry.key = key
        entry.value = value

    onnx.checker.check_model(onnx_model)

    print(f"- Activation  : {activation_op:>7} hidden, {output_op} output")
    print(f"- Temperature : {temperature:>7g}")
    print(f"- Layer Sizes : {str(layer_sizes):>7}")
    print(f"- Model Depth : {len(layer_sizes):>7}")
    print(f"- Total Params: {total_params:>7} ({total_params_bytes:>7} B)")

    distribution_bytes = representation_size * 8

    total_inputs = layer_sizes[0]
    total_inputs_bytes = total_inputs * distribution_bytes
    print(f"- Total Inputs: {total_inputs:>7} ({total_inputs_bytes:>7} B)")

    total_nodes = sum(layer_sizes) + layer_sizes[-1]
    total_nodes_bytes = total_nodes * distribution_bytes
    print(f"- Total Nodes : {total_nodes:>7} ({total_nodes_bytes:>7} B)")

    total_memory = total_params_bytes + sum(layer_sizes) * distribution_bytes
    print(f"- Total Memory: {'':>7}  {total_memory:>7} B")

    return onnx_model


def report(
    model: onnx.ModelProto,
    features: np.ndarray,
    labels: np.ndarray,
    test_indices: np.ndarray,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    activation: str = DEFAULT_ACTIVATION,
    output_activation: str = DEFAULT_OUTPUT_ACTIVATION,
):
    """
    Evaluate the saved model with the ONNX reference implementation and print
    the held-out samples with their outputs, to audit the compute module
    against.

    With a SoftMax output those outputs are probabilities. With a SoftPlus one
    they are unbounded positive scores, so they are labeled as scores and they
    do not sum to one; the predicted species, being an argmax, is the same
    either way.
    """

    runner = ReferenceEvaluator(model)

    def run(sample: np.ndarray) -> np.ndarray:
        outputs = runner.run(
            output_names=None,
            feed_inputs={
                "X0": sample.astype(np.float32).reshape(1, IRIS_INPUT_SIZE)
            },
        )
        return outputs[0][0]

    output_op, output_function = OUTPUT_ACTIVATIONS[output_activation]
    is_probability = output_activation == "softmax"

    # The float32 ONNX graph should agree with the float64 NumPy model it was
    # built from. A large disagreement means the two have drifted apart.
    _, _, logits, _ = forward(features, weights, biases, activation)
    reference_outputs = output_function(logits)
    onnx_outputs = np.array([run(sample) for sample in features])
    max_deviation = np.abs(onnx_outputs - reference_outputs).max()
    print(f"- ONNX vs NumPy max deviation: {max_deviation:.3e}")

    predictions = onnx_outputs.argmax(axis=1)

    # Neither the output activation nor the temperature may change which
    # species wins: SoftPlus is strictly increasing and the temperature is a
    # positive dilation, so both preserve the order of the logits. Check that
    # rather than assume it.
    if not np.array_equal(predictions, _softmax(logits).argmax(axis=1)):
        raise AssertionError(
            "The output activation changed the predicted species, which a "
            "monotone function cannot do. The model is not what it should be."
        )
    train_mask = np.ones(len(features), dtype=bool)
    train_mask[test_indices] = False

    print(
        f"- Accuracy    : "
        f"{(predictions[train_mask] == labels[train_mask]).mean():.2%} train, "
        f"{(predictions[test_indices] == labels[test_indices]).mean():.2%} "
        f"held-out"
    )

    print()
    quantity = "probabilities" if is_probability else f"{output_op} scores"
    print(f"Held-out samples, in centimetres, with the model {quantity}:")
    print()
    header = (
        f"{'sepal l':>7} {'sepal w':>7} {'petal l':>7} {'petal w':>7}  "
        f"{'true':<10} {'predicted':<10} "
        + " ".join(f"{name[:9]:>9}" for name in CLASS_NAMES)
    )
    print(header)
    print("-" * len(header))

    for index in test_indices:
        outputs = onnx_outputs[index]
        flag = " " if predictions[index] == labels[index] else " <- wrong"
        print(
            " ".join(f"{value:>7.1f}" for value in features[index])
            + f"  {CLASS_NAMES[labels[index]]:<10} "
            f"{CLASS_NAMES[predictions[index]]:<10} "
            + " ".join(f"{value:>9.4f}" for value in outputs)
            + flag
        )

    # The most useful sample to drive the demo with is the one the model is
    # least sure about: it is where input uncertainty visibly moves the output
    # distributions, rather than leaving a saturated near-certain answer.
    margins = np.sort(onnx_outputs[test_indices], axis=1)
    closest = test_indices[np.argmin(margins[:, -1] - margins[:, -2])]

    print()
    print(
        f"The held-out sample the model is least certain about is "
        f"{features[closest]} cm (a true {CLASS_NAMES[labels[closest]]}), "
        f"with {quantity} {onnx_outputs[closest].round(4)}."
    )
    print("Run it on the compute module, with and without measurement")
    print("uncertainty of a millimetre on every measurement:")
    print()
    # Format with an explicit decimal place. In the concise uncertainty
    # notation the uncertainty applies to the last digit given, so `3(1)` is
    # 3 +/- 1 cm whereas `3.0(1)` is the 3.0 +/- 0.1 cm that is meant here.
    print(
        "  --input "
        + " ".join(f"{value:.1f}" for value in features[closest])
    )
    print(
        "  --input "
        + " ".join(f'"{value:.1f}(1)"' for value in features[closest])
    )


def gen_header_file(
    model_name: str,
    header_path: str,
    output_activation: str = DEFAULT_OUTPUT_ACTIVATION,
    temperature: float = DEFAULT_TEMPERATURE,
):
    # The name becomes part of C identifiers, so it has to be one.
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", model_name):
        raise ValueError(
            f"The model name {model_name!r} is not a valid C identifier, so "
            f"the generated header would not compile. Choose a --model-path "
            f"whose file name holds only letters, digits and underscores."
        )

    output_op, _ = OUTPUT_ACTIVATIONS[output_activation]

    text = ""
    text += "/*\n"
    text += " * This file is autogenerated from gen_mlp_iris_onnx.py.\n"
    text += " * DO NOT EDIT.\n"
    text += " *\n"
    text += " * The model takes the four measurements of an iris flower, in\n"
    text += " * centimetres, in this order:\n"
    for name in FEATURE_NAMES:
        text += f" *     {name}\n"
    text += " *\n"
    if output_activation == "softmax":
        text += " * and returns the SoftMax probability of each species, in\n"
        text += " * this order:\n"
    else:
        text += f" * and returns an unbounded positive {output_op} score for\n"
        text += " * each species, in this order. The scores rank the species\n"
        text += " * exactly as the SoftMax probabilities would, but they are\n"
        text += " * not probabilities and they do not sum to one:\n"

    for name in CLASS_NAMES:
        text += f" *     {name}\n"

    if temperature != DEFAULT_TEMPERATURE:
        text += " *\n"
        text += (f" * The logits are divided by a temperature of "
                 f"{temperature:g},\n")
        text += " * folded into the output layer's parameters. That does not\n"
        text += " * change which species wins, only how sharp the output is.\n"

    text += " */\n"
    text += "\n"
    text += "#pragma once\n"
    text += "\n"
    text += f"#define k_onnx_{model_name}_input_tensors 1\n"
    text += f"#define k_onnx_{model_name}_input_size {IRIS_INPUT_SIZE}\n"
    text += f"#define k_onnx_{model_name}_output_size {IRIS_OUTPUT_SIZE}\n"
    text += "\n"
    text += "\n"
    text += "OMTensorList *\n"
    text += f"run_main_graph_{model_name}(OMTensorList *);"

    with open(header_path, "w") as f:
        f.write(text)


def parse_arguments(
    explicit_args: list[str] | None = None,
):
    parser = argparse.ArgumentParser(
        description="Train an MLP-type ONNX model on the Iris flower dataset"
    )

    parser.add_argument(
        "--hidden-sizes",
        nargs="+",
        type=int,
        help=f"Widths of the hidden Fully-Connected layers. The input width \
            ({IRIS_INPUT_SIZE}) and output width ({IRIS_OUTPUT_SIZE}) are \
            fixed by the dataset. Default: {DEFAULT_HIDDEN_SIZES}",
        default=DEFAULT_HIDDEN_SIZES,
    )

    parser.add_argument(
        "--activation",
        type=str,
        choices=sorted(ACTIVATIONS),
        help=f"Hidden-layer activation function. \
            Default: {DEFAULT_ACTIVATION}",
        default=DEFAULT_ACTIVATION,
    )

    parser.add_argument(
        "--output-activation",
        type=str,
        choices=sorted(OUTPUT_ACTIVATIONS),
        help=f"Output-layer activation function. Training is unaffected: \
            SoftPlus is monotone, so it classifies identically to SoftMax \
            from the same weights, but its outputs are scores rather than \
            probabilities. Default: {DEFAULT_OUTPUT_ACTIVATION}",
        default=DEFAULT_OUTPUT_ACTIVATION,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        help=f"SoftMax temperature, folded into the output layer rather than \
            emitted as an operator, so the graph is unchanged. Above 1 the \
            output is flatter and below 1 sharper; the predicted species and \
            the accuracy are the same at every temperature. \
            Default: {DEFAULT_TEMPERATURE:g}",
        default=DEFAULT_TEMPERATURE,
    )

    parser.add_argument(
        "--model-path",
        type=str,
        help=f"Path of the generated ONNX model. \
            Default: {DEFAULT_MODEL_FILENAME}, with _<activation> appended \
            for a hidden activation other than {DEFAULT_ACTIVATION}, \
            _out_<activation> for an output activation other than \
            {DEFAULT_OUTPUT_ACTIVATION}, and _t<temperature> for a \
            temperature other than {DEFAULT_TEMPERATURE:g}",
        default=None,
    )

    parser.add_argument(
        "--header-path",
        type=str,
        help="Path of the generated C header file. \
            Default: onnx_<model name>_constants.h",
        default=None,
    )

    parser.add_argument(
        "--representation-size",
        type=int,
        help=f"The SoC application representation size. \
            Used for estimating the memory requirements. \
            Default: {DEFAULT_REPRESENTATION_SIZE}",
        default=DEFAULT_REPRESENTATION_SIZE,
    )

    parser.add_argument(
        "--seed",
        type=int,
        help=f"Seed of the train/test split and the weight initialization. \
            Default: {DEFAULT_SEED}",
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        help=f"Number of full-batch gradient-descent iterations. \
            Default: {DEFAULT_ITERATIONS}",
        default=DEFAULT_ITERATIONS,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        help=f"Gradient-descent learning rate. \
            Default: {DEFAULT_LEARNING_RATE}",
        default=DEFAULT_LEARNING_RATE,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        help=f"L2 weight decay. Keeps the weights, and with them the SoftMax \
            output, from saturating. Default: {DEFAULT_WEIGHT_DECAY}",
        default=DEFAULT_WEIGHT_DECAY,
    )

    parser.add_argument(
        "--test-per-class",
        type=int,
        help=f"Number of held-out samples per species. \
            Default: {DEFAULT_TEST_PER_CLASS}",
        default=DEFAULT_TEST_PER_CLASS,
    )

    args = parser.parse_args(explicit_args)
    return args


def main(
    explicit_args: list[str] | None = None,
):
    args = parse_arguments(explicit_args=explicit_args)

    # Derive the output paths from the configuration, so that generating one
    # model does not overwrite another, and so that the header always matches
    # the model it belongs to. The temperature goes in with its decimal point
    # replaced, since the name becomes part of C identifiers.
    if args.model_path is None:
        name = pathlib.Path(DEFAULT_MODEL_FILENAME).stem
        if args.activation != DEFAULT_ACTIVATION:
            name += f"_{args.activation}"
        if args.output_activation != DEFAULT_OUTPUT_ACTIVATION:
            name += f"_out_{args.output_activation}"
        if args.temperature != DEFAULT_TEMPERATURE:
            name += "_t" + f"{args.temperature:g}".replace(".", "p")
        args.model_path = f"{name}.onnx"

    if args.header_path is None:
        model_name = pathlib.Path(args.model_path).stem
        args.header_path = f"onnx_{model_name}_constants.h"

    features, labels = load_dataset()
    train_indices, test_indices = split_dataset(
        features=features,
        labels=labels,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )

    train_features = features[train_indices]

    # Standardise on the training-set statistics only, so that the held-out
    # samples stay held out.
    mean = train_features.mean(axis=0)
    deviation = train_features.std(axis=0)

    weights, biases = train(
        train_inputs=(train_features - mean) / deviation,
        train_labels=labels[train_indices],
        hidden_sizes=args.hidden_sizes,
        seed=args.seed,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        activation=args.activation,
    )

    weights, biases = fold_standardisation(
        weights=weights,
        biases=biases,
        mean=mean,
        deviation=deviation,
    )

    untempered_logits = forward(features, weights, biases, args.activation)[2]

    weights, biases = fold_temperature(
        weights=weights,
        biases=biases,
        temperature=args.temperature,
    )

    # A positive dilation of the logits cannot reorder them, so the temperature
    # must leave every prediction alone. Check it on the whole dataset.
    tempered_logits = forward(features, weights, biases, args.activation)[2]
    if not np.array_equal(
        untempered_logits.argmax(axis=1), tempered_logits.argmax(axis=1)
    ):
        raise AssertionError(
            f"A temperature of {args.temperature:g} changed a prediction, "
            f"which a positive dilation cannot do."
        )

    onnx_model = gen_model(
        weights=weights,
        biases=biases,
        representation_size=args.representation_size,
        activation=args.activation,
        output_activation=args.output_activation,
        temperature=args.temperature,
    )
    onnx.save(onnx_model, args.model_path)

    # The model name becomes part of C identifiers, so take the file stem
    # rather than the path: a `--model-path` with directories in it would
    # otherwise produce a header that does not compile.
    gen_header_file(
        pathlib.Path(args.model_path).stem,
        args.header_path,
        output_activation=args.output_activation,
        temperature=args.temperature,
    )

    report(
        model=onnx_model,
        features=features,
        labels=labels,
        test_indices=test_indices,
        weights=weights,
        biases=biases,
        activation=args.activation,
        output_activation=args.output_activation,
    )


if __name__ == "__main__":
    main()
