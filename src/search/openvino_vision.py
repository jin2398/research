"""Optional FP32 Intel GPU inference for search uploads."""

from __future__ import annotations

import os
from queue import LifoQueue

import numpy as np


class OpenVinoVisionSession:
    def __init__(self, model_path):
        import openvino as ov

        jobs = int(os.getenv("SEARCH_OPENVINO_REQUESTS", "4"))
        if jobs < 1:
            raise ValueError("SEARCH_OPENVINO_REQUESTS must be positive")
        core = ov.Core()
        model = core.read_model(str(model_path.resolve()))
        model.reshape([1, 3, 224, 224])
        compiled = core.compile_model(model, "GPU", {"INFERENCE_PRECISION_HINT": "f32",
                                                       "PERFORMANCE_HINT": "LATENCY"})
        if compiled.get_property("INFERENCE_PRECISION_HINT") != ov.Type.f32:
            raise ValueError("The OpenVINO GPU session requires FP32 precision")
        self.input = compiled.input(0)
        self.output = compiled.output(0)
        if self.output.any_name != "image_features":
            raise ValueError("Unexpected OpenVINO CLIP image output")
        self.requests = LifoQueue(maxsize=jobs)
        for _ in range(jobs):
            self.requests.put(compiled.create_infer_request())

    def run(self, outputs, inputs):
        if outputs != ["image_features"] or set(inputs) != {"pixel_values"}:
            raise ValueError("Unexpected OpenVINO vision request")
        values = inputs["pixel_values"]
        request = self.requests.get()
        try:
            embeddings = [request.infer({self.input: row[None, ...]}, share_outputs=False)[self.output]
                          for row in values]
            return [np.concatenate(embeddings)]
        finally:
            self.requests.put(request)

    def run_with_auxiliary(self, values, auxiliary):
        """Run CPU work on the caller while its single image is on the GPU."""
        if len(values) != 1:
            raise ValueError("Overlapped vision expects one image")
        request = self.requests.get()
        try:
            request.start_async({self.input: values}, share_inputs=False)
            try:
                auxiliary()
            finally:
                request.wait()
            return request.get_tensor(self.output).data.copy()
        finally:
            self.requests.put(request)
