"""Inference backends for YOLOX-S: TensorRT engine, ONNX Runtime and PyTorch FP32 reference.

Both expose the same interface:
  infer(blob) -> (raw head output 1xNx85 float32, inference-only ms)
  bench(warmup, iters) -> latency stats on the last input
  memory_info() -> dict of backend-specific memory figures
  close()
"Inference-only" excludes pre/post-processing and host<->device copies.
"""

import time
from pathlib import Path

import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart


def _ck(result):
    err = result[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error: {err}")
    if len(result) == 1:
        return None
    return result[1] if len(result) == 2 else result[1:]


def stats(samples_ms):
    a = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "iters": int(a.size),
    }


def device_used_bytes():
    """Device-wide used memory (cudaMemGetInfo). Includes other processes."""
    free, total = _ck(cudart.cudaMemGetInfo())
    return total - free


class TrtRunner:
    def __init__(self, engine_path):
        logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize engine: {engine_path}")
        self.ctx = self.engine.create_execution_context()
        self.stream = _ck(cudart.cudaStreamCreate())
        self.host, self.dev = {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            self.host[name] = np.empty(shape, dtype=dtype)
            self.dev[name] = _ck(cudart.cudaMalloc(self.host[name].nbytes))
            self.ctx.set_tensor_address(name, self.dev[name])
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

    def _memcpy(self, dst, src, nbytes, kind):
        _ck(cudart.cudaMemcpyAsync(dst, src, nbytes, kind, self.stream))

    def _execute(self):
        if not self.ctx.execute_async_v3(self.stream):
            raise RuntimeError("TensorRT execution failed")
        _ck(cudart.cudaStreamSynchronize(self.stream))

    def infer(self, blob):
        h_in, h_out = self.host[self.input_name], self.host[self.output_name]
        np.copyto(h_in, blob)
        self._memcpy(self.dev[self.input_name], h_in.ctypes.data, h_in.nbytes,
                     cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        _ck(cudart.cudaStreamSynchronize(self.stream))
        t0 = time.perf_counter()
        self._execute()
        ms = (time.perf_counter() - t0) * 1e3
        self._memcpy(h_out.ctypes.data, self.dev[self.output_name], h_out.nbytes,
                     cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        _ck(cudart.cudaStreamSynchronize(self.stream))
        return h_out.astype(np.float32), ms

    # Stage-by-stage API (experiment 003). Each call ends with a stream sync, so
    # wall-clock time around it covers exactly that stage.
    def upload(self, blob):
        """Host -> device copy straight from a contiguous float32 blob (pageable memory)."""
        if blob.dtype != np.float32 or not blob.flags["C_CONTIGUOUS"] or blob.nbytes != self.host[self.input_name].nbytes:
            raise ValueError("blob must be a contiguous float32 array of the engine input shape")
        self._memcpy(self.dev[self.input_name], blob.ctypes.data, blob.nbytes,
                     cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        _ck(cudart.cudaStreamSynchronize(self.stream))

    def execute(self):
        self._execute()

    def download(self):
        """Device -> host copy into the runner's output buffer (overwritten by the next call)."""
        h_out = self.host[self.output_name]
        self._memcpy(h_out.ctypes.data, self.dev[self.output_name], h_out.nbytes,
                     cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        _ck(cudart.cudaStreamSynchronize(self.stream))
        return h_out

    def bench(self, warmup, iters):
        for _ in range(warmup):
            self._execute()
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            self._execute()
            samples.append((time.perf_counter() - t0) * 1e3)
        return stats(samples)

    def memory_info(self):
        eng = self.engine
        act = getattr(eng, "device_memory_size_v2", None)
        if act is None:
            act = eng.device_memory_size
        return {
            "engine_device_memory_bytes": int(act),
            "io_buffer_bytes": int(sum(h.nbytes for h in self.host.values())),
        }

    def close(self):
        for ptr in self.dev.values():
            _ck(cudart.cudaFree(ptr))
        self.dev.clear()
        _ck(cudart.cudaStreamDestroy(self.stream))


class OrtRunner:
    """ONNX Runtime session (CUDA EP, TF32 off; CPU EP as fallback).

    Used to run a Q/DQ ONNX model as the reference for its TensorRT engine:
    ORT executes QuantizeLinear/DequantizeLinear and the float ops literally
    (simulated quantization). Latency includes ORT's host<->device copies.
    """

    def __init__(self, onnx_path, providers=("CUDAExecutionProvider", "CPUExecutionProvider")):
        import onnxruntime as ort

        provider_list = [("CUDAExecutionProvider", {"use_tf32": 0}) if p == "CUDAExecutionProvider" else p
                         for p in providers]
        self.sess = ort.InferenceSession(str(onnx_path), providers=provider_list)
        self.input_name = self.sess.get_inputs()[0].name
        self.blob = None

    def infer(self, blob):
        self.blob = blob
        t0 = time.perf_counter()
        out = self.sess.run(None, {self.input_name: blob})[0]
        return out.astype(np.float32), (time.perf_counter() - t0) * 1e3

    def bench(self, warmup, iters):
        for _ in range(warmup):
            self.sess.run(None, {self.input_name: self.blob})
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            self.sess.run(None, {self.input_name: self.blob})
            samples.append((time.perf_counter() - t0) * 1e3)
        return stats(samples)

    def memory_info(self):
        return {"ort_providers": self.sess.get_providers()}

    def close(self):
        pass


class TorchRunner:
    """FP32 PyTorch reference on CUDA (TF32 disabled), head decoding off."""

    def __init__(self, ckpt, name="yolox-s"):
        import torch
        from yolox.exp import get_exp

        self.torch = torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = get_exp(None, name).get_model()
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state))
        model.head.decode_in_inference = False
        self.model = model.cuda().eval()
        self.x = None
        torch.cuda.reset_peak_memory_stats()

    def infer(self, blob):
        self.x = self.torch.from_numpy(blob).cuda()
        self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model(self.x)
        self.torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        return out.float().cpu().numpy(), ms

    def bench(self, warmup, iters):
        for _ in range(warmup):
            with self.torch.inference_mode():
                self.model(self.x)
        self.torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with self.torch.inference_mode():
                self.model(self.x)
            self.torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        return stats(samples)

    def memory_info(self):
        return {
            "torch_max_allocated_bytes": int(self.torch.cuda.max_memory_allocated()),
            "torch_max_reserved_bytes": int(self.torch.cuda.max_memory_reserved()),
        }

    def close(self):
        pass
