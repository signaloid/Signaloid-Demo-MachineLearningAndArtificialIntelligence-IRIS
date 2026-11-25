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
Generate the C header holding the weights of the Iris MLP demo.

The demo evaluates the trained multilayer perceptron in plain C, so the
weights that `gen_mlp_iris_onnx.py` stored in the ONNX model have to be
embedded in the C sources. This script reads the ONNX graph, checks that
it has the structure the C kernel implements (a MatMul and Add pair per
fully connected layer, a ReLU after every hidden layer, and a SoftMax on
the output) and writes every layer's weights and biases to a header,
together with a table of the layers that the kernel walks in order.

Usage:
    python3 extract_onnx_weights.py

The defaults read `models/model_iris.onnx` and write
`src/iris-modelWeights.h`. Both paths can be overridden, see `--help`.
"""

import argparse
import pathlib

import numpy as np
import onnx
from onnx import numpy_helper


SCRIPT_DIRECTORY = pathlib.Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = SCRIPT_DIRECTORY.parent / "models" / "model_iris.onnx"
DEFAULT_HEADER_PATH = (
    SCRIPT_DIRECTORY.parent / "src" / "iris-modelWeights.h"
)

# Values per line in the generated arrays, chosen to keep the lines
# within the 120 character limit of the C coding convention.
VALUES_PER_LINE = 6

# The order of the inputs and outputs of the model, fixed by the dataset
# and by `gen_mlp_iris_onnx.py`. Written into the header comment so that
# the C sources document what the weights expect and produce.
FEATURE_NAMES = [
    "sepal length",
    "sepal width",
    "petal length",
    "petal width",
]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

HIDDEN_ACTIVATION_OP = "Relu"
OUTPUT_ACTIVATION_OP = "Softmax"

LICENSE_HEADER = (
    "/*\n"
    " *\tCopyright (c) 2026, Signaloid.\n"
    " *\n"
    " *\tPermission is hereby granted, free of charge, to any person "
    "obtaining a copy\n"
    " *\tof this software and associated documentation files (the "
    "\"Software\"), to deal\n"
    " *\tin the Software without restriction, including without limitation "
    "the rights\n"
    " *\tto use, copy, modify, merge, publish, distribute, sublicense, "
    "and/or sell\n"
    " *\tcopies of the Software, and to permit persons to whom the "
    "Software is\n"
    " *\tfurnished to do so, subject to the following conditions:\n"
    " *\n"
    " *\tThe above copyright notice and this permission notice shall be "
    "included in all\n"
    " *\tcopies or substantial portions of the Software.\n"
    " *\n"
    " *\tTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, "
    "EXPRESS OR\n"
    " *\tIMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF "
    "MERCHANTABILITY,\n"
    " *\tFITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT "
    "SHALL THE\n"
    " *\tAUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR "
    "OTHER\n"
    " *\tLIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, "
    "ARISING FROM,\n"
    " *\tOUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER "
    "DEALINGS IN THE\n"
    " *\tSOFTWARE.\n"
    " */\n"
)


def load_layers(
    model: onnx.ModelProto,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Read the fully connected layers out of the ONNX graph.

    The graph has to be the one `gen_mlp_iris_onnx.py` emits with its
    default activations: `MatMul`, `Add`, `Relu` for every hidden layer
    and `MatMul`, `Add`, `Softmax` for the output layer, each node fed by
    the one before it. Anything else is refused, because the C kernel
    implements exactly that structure.

    Args:
        model: The loaded ONNX model.

    Returns:
        One `(weights, biases)` pair per layer, in evaluation order. The
        weights have one row per input and one column per output, as the
        ONNX `MatMul` multiplies a row vector of inputs by them.

    Raises:
        ValueError: The graph is not of the supported structure.
    """
    initializers = {
        tensor.name: numpy_helper.to_array(tensor)
        for tensor in model.graph.initializer
    }
    nodes = list(model.graph.node)
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    expected_input = model.graph.input[0].name
    index = 0

    while index < len(nodes):
        if index + 3 > len(nodes):
            raise ValueError(
                "The graph ends with an incomplete layer. Every layer is a "
                "MatMul, an Add and an activation."
            )

        matmul, add, activation = nodes[index:index + 3]
        index += 3
        is_output_layer = index == len(nodes)
        expected_activation = (
            OUTPUT_ACTIVATION_OP if is_output_layer else HIDDEN_ACTIVATION_OP
        )

        if (matmul.op_type, add.op_type) != ("MatMul", "Add"):
            raise ValueError(
                f"Layer {len(layers)} is {matmul.op_type} then "
                f"{add.op_type}, not MatMul then Add."
            )

        if activation.op_type != expected_activation:
            raise ValueError(
                f"Layer {len(layers)} ends in {activation.op_type}. The C "
                f"kernel implements {HIDDEN_ACTIVATION_OP} hidden layers "
                f"and a {OUTPUT_ACTIVATION_OP} output only, so retrain with "
                f"the default activations of gen_mlp_iris_onnx.py."
            )

        if (
            matmul.input[0] != expected_input
            or add.input[0] != matmul.output[0]
            or activation.input[0] != add.output[0]
        ):
            raise ValueError(
                f"The nodes of layer {len(layers)} are not fed by one "
                f"another in order."
            )

        weights = initializers[matmul.input[1]]
        biases = initializers[add.input[1]].reshape(-1)

        if weights.dtype != np.float32 or biases.dtype != np.float32:
            raise ValueError(
                f"Layer {len(layers)} is not float32, the precision the C "
                f"kernel computes in."
            )

        if weights.ndim != 2 or biases.shape[0] != weights.shape[1]:
            raise ValueError(
                f"Layer {len(layers)} has weights of shape {weights.shape} "
                f"and biases of shape {biases.shape}."
            )

        if layers and layers[-1][0].shape[1] != weights.shape[0]:
            raise ValueError(
                f"Layer {len(layers)} takes {weights.shape[0]} inputs but "
                f"the layer before it produces {layers[-1][0].shape[1]}."
            )

        layers.append((weights, biases))
        expected_input = activation.output[0]

    if not layers:
        raise ValueError("The graph has no layers.")

    if expected_input != model.graph.output[0].name:
        raise ValueError("The last node does not produce the graph output.")

    if layers[0][0].shape[0] != len(FEATURE_NAMES):
        raise ValueError(
            f"The model takes {layers[0][0].shape[0]} inputs, not the "
            f"{len(FEATURE_NAMES)} measurements of the Iris dataset."
        )

    if layers[-1][0].shape[1] != len(CLASS_NAMES):
        raise ValueError(
            f"The model produces {layers[-1][0].shape[1]} outputs, not the "
            f"{len(CLASS_NAMES)} species of the Iris dataset."
        )

    return layers


def format_values(values: np.ndarray) -> str:
    """
    Format a flat array of float32 values as the body of a C initializer.

    Args:
        values: The values, in the order they appear in the array.

    Returns:
        The values as C float literals, `VALUES_PER_LINE` per line, each
        line indented by one tab, with the literals aligned in columns as
        uncrustify lays them out. Nine significant digits round-trip a
        float32 exactly.
    """
    literals = [f"{float(value):.9g}f," for value in values.reshape(-1)]
    rows = [
        literals[start:start + VALUES_PER_LINE]
        for start in range(0, len(literals), VALUES_PER_LINE)
    ]
    column_count = max(len(row) for row in rows)
    column_widths = [
        max(len(row[column]) for row in rows if column < len(row))
        for column in range(column_count)
    ]
    lines = [
        "\t" + " ".join(
            literal.ljust(column_widths[column])
            for column, literal in enumerate(row)
        ).rstrip()
        for row in rows
    ]

    return "\n".join(lines) + "\n"


def generate_header(
    layers: list[tuple[np.ndarray, np.ndarray]],
    metadata: dict[str, str],
    model_path: pathlib.Path,
) -> str:
    """
    Render the C header for the layers.

    Args:
        layers: The `(weights, biases)` pairs from `load_layers`.
        metadata: The `metadata_props` of the model, recorded in the
            header comment so that a tempered or otherwise unusual model
            can be told from the default one.
        model_path: The path of the model, for the header comment.

    Returns:
        The header text.
    """
    layer_sizes = [layers[0][0].shape[0]] + [
        weights.shape[1] for weights, _ in layers
    ]
    script_name = pathlib.Path(__file__).name

    text = LICENSE_HEADER
    text += "\n"
    text += "/*\n"
    text += f" *\tThis file is generated by `scripts/{script_name}` from\n"
    text += f" *\t`models/{model_path.name}`. DO NOT EDIT. Regenerate it "
    text += "with `make gen-weights`.\n"
    text += " *\n"
    text += " *\tThe model takes the measurements of an iris flower, in "
    text += "centimetres, in this order:\n"
    for name in FEATURE_NAMES:
        text += f" *\t\t{name}\n"
    text += " *\n"
    text += " *\tand returns the SoftMax probability of each species, in "
    text += "this order:\n"
    for name in CLASS_NAMES:
        text += f" *\t\t{name}\n"
    text += " *\n"
    text += " *\tLayer sizes: "
    text += " -> ".join(str(size) for size in layer_sizes) + ".\n"
    text += f" *\t{HIDDEN_ACTIVATION_OP} follows every hidden layer and "
    text += f"{OUTPUT_ACTIVATION_OP} the output layer.\n"
    text += " *\n"
    text += " *\tThe weights of a layer are stored row-major with one row "
    text += "per input, as the ONNX\n"
    text += " *\t`MatMul` multiplies a row vector of inputs by them.\n"
    if metadata:
        text += " *\n"
        text += " *\tModel metadata:\n"
        for key, value in metadata.items():
            text += f" *\t\t{key} = {value}\n"
    text += " */\n"
    text += "\n"
    text += "#pragma once\n"
    text += "\n"
    text += "#include \"iris-modelTypes.h\"\n"
    text += "\n"
    constants = [
        ("kIrisModelInputSize", layer_sizes[0]),
        ("kIrisModelOutputSize", layer_sizes[-1]),
        ("kIrisModelLayerCount", len(layers)),
        ("kIrisModelMaxLayerWidth", max(layer_sizes)),
    ]
    name_width = max(len(name) for name, _ in constants) + 1

    text += "enum\n"
    text += "{\n"
    for name, value in constants:
        text += f"\t{name.ljust(name_width)}= {value},\n"
    text += "};\n"

    for layer, (weights, biases) in enumerate(layers):
        input_size, output_size = weights.shape
        text += "\n"
        text += f"static const float kIrisModelLayer{layer}Weights"
        text += f"[{input_size} * {output_size}] =\n"
        text += "{\n"
        text += format_values(weights)
        text += "};\n"
        text += "\n"
        text += f"static const float kIrisModelLayer{layer}Biases"
        text += f"[{output_size}] =\n"
        text += "{\n"
        text += format_values(biases)
        text += "};\n"

    text += "\n"
    text += "static const IrisModelLayer kIrisModelLayers"
    text += "[kIrisModelLayerCount] =\n"
    text += "{\n"
    for layer, (weights, biases) in enumerate(layers):
        input_size, output_size = weights.shape
        fields = [
            (".inputSize", str(input_size)),
            (".outputSize", str(output_size)),
            (".weights", f"kIrisModelLayer{layer}Weights"),
            (".biases", f"kIrisModelLayer{layer}Biases"),
        ]
        field_width = max(len(name) for name, _ in fields) + 1

        text += "\t{\n"
        for name, value in fields:
            text += f"\t\t{name.ljust(field_width)}= {value},\n"
        text += "\t},\n"
    text += "};\n"

    return text


def parse_arguments() -> argparse.Namespace:
    """
    Parse the command line.

    Returns:
        The parsed arguments, with `model_path` and `header_path`.
    """
    parser = argparse.ArgumentParser(
        description="Generate the C weights header of the Iris MLP demo "
        "from its ONNX model."
    )
    parser.add_argument(
        "--model-path",
        type=pathlib.Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path of the ONNX model to read. Default: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--header-path",
        type=pathlib.Path,
        default=DEFAULT_HEADER_PATH,
        help=f"Path of the C header to write. Default: {DEFAULT_HEADER_PATH}",
    )

    return parser.parse_args()


def main() -> None:
    """
    Read the model, check it, and write the header.
    """
    arguments = parse_arguments()
    model = onnx.load(arguments.model_path)
    layers = load_layers(model)
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    header = generate_header(layers, metadata, arguments.model_path)

    arguments.header_path.write_text(header)

    layer_sizes = [layers[0][0].shape[0]] + [
        weights.shape[1] for weights, _ in layers
    ]
    parameters = sum(weights.size + biases.size for weights, biases in layers)
    print(
        f"Wrote {arguments.header_path}: layer sizes "
        f"{' -> '.join(str(size) for size in layer_sizes)}, "
        f"{parameters} parameters."
    )


if __name__ == "__main__":
    main()
