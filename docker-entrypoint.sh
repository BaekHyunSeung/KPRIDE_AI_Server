#!/bin/sh
set -e

engine="${MODEL_ENGINE_PATH:-models/ctr_gcn_binary_fp16.engine}"
case "$engine" in /*) ;; *) engine="/app/ai_server/$engine" ;; esac

# Engines only run on the TensorRT version that built them, so rebuild when needed.
if ! python3 -c "import sys, tensorrt as trt
runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
sys.exit(0 if runtime.deserialize_cuda_engine(open(sys.argv[1], 'rb').read()) else 1)" "$engine" 2>/dev/null
then
    echo "Building TensorRT engine: $engine"
    /usr/src/tensorrt/bin/trtexec --onnx=/app/ai_server/models/ctr_gcn_binary.onnx \
        --saveEngine="$engine" --fp16 --skipInference
fi

exec python3 -m ai_server.main
