# Scripts

The C demo evaluates the Iris multilayer perceptron with weights embedded in
`src/iris-modelWeights.h`. This folder holds the scripts that train the model
in `models/model_iris.onnx` and extract those weights from it. Install the
dependencies with:
```
pip install -r scripts/requirements.txt
```

## gen_mlp_iris_onnx.py
Trains the model on the embedded copy of the Iris flower dataset and exports
it as ONNX.
Training is seeded, so running it again reproduces `models/model_iris.onnx`.
The script also writes a small constants header for the firmware it was
written for, which this demo does not use. From the repository root:
```
make gen-model
```
Run it with `--help` for the hidden layer widths, the activations, the SoftMax
temperature, and the training hyper-parameters. The C kernel implements ReLU
hidden layers and a SoftMax output of any depth and width, so only the default
activations can be extracted.

## extract_onnx_weights.py
Reads `models/model_iris.onnx`, checks that its graph is the MatMul, Add, ReLU, and
SoftMax structure the C kernel implements, and writes every layer's weights
and biases to `src/iris-modelWeights.h`. Run it after retraining, from the
repository root:
```
make gen-weights
```
