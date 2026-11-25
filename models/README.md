# Models

## model_iris.onnx
The trained ONNX model, a 4 → 16 → 3 multilayer perceptron with a ReLU hidden
layer and a SoftMax output. `src/model_iris.onnx` is a symlink to it. With
`USE_ONNX=1` the build compiles it with the UxHw SDK's onnx-mlir, so retraining
takes effect at the next build. The plain C kernel also needs `make gen-weights`.

It is written by `make gen-model` and read by `make gen-weights`. See
[`scripts/README.md`](../scripts/README.md).
