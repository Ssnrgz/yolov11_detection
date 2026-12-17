#!/usr/bin/env python3
# Copyright (c) 2026 Ssnrgz. MIT License.
"""Hand-encode a tiny ONNX model (no onnx package needed) for backend tests.

Regenerate with:  python3 test/make_tiny_onnx.py test/data/tiny_yolo.onnx

Graph: images[1,3,640,640] -> Conv(1x1, stride 320, zero weights, bias B) -> [1,6,2,2]
       -> Reshape([1,6,4]) -> output0[1,6,4]
Every anchor therefore outputs the bias: (cx, cy, w, h, score_class0, score_class1).
"""
import struct
import sys


def varint(n):
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out += bytes([b | 0x80])
        else:
            return out + bytes([b])


def key(field, wire):
    return varint((field << 3) | wire)


def f_varint(field, n):
    return key(field, 0) + varint(n)


def f_bytes(field, data):
    if isinstance(data, str):
        data = data.encode()
    return key(field, 2) + varint(len(data)) + data


def tensor(name, dims, dtype, raw):
    msg = b"".join(f_varint(1, d) for d in dims) + f_varint(2, dtype) + f_bytes(8, name) + f_bytes(9, raw)
    return msg


def attr_ints(name, values):
    return f_bytes(1, name) + f_varint(20, 7) + b"".join(f_varint(8, v) for v in values)


def node(inputs, outputs, op, name, attrs=()):
    return (b"".join(f_bytes(1, i) for i in inputs) + b"".join(f_bytes(2, o) for o in outputs)
            + f_bytes(3, name) + f_bytes(4, op) + b"".join(f_bytes(5, a) for a in attrs))


def value_info(name, dims):
    shape = b"".join(f_bytes(1, f_varint(1, d)) for d in dims)
    tensor_type = f_varint(1, 1) + f_bytes(2, shape)
    return f_bytes(1, name) + f_bytes(2, f_bytes(1, tensor_type))


def main(path, bias):
    FLOAT, INT64 = 1, 7
    weights = tensor("W", [6, 3, 1, 1], FLOAT, struct.pack("<18f", *([0.0] * 18)))
    b = tensor("B", [6], FLOAT, struct.pack("<6f", *bias))
    shape = tensor("shape", [3], INT64, struct.pack("<3q", 1, 6, 4))
    graph = (
        f_bytes(1, node(["images", "W", "B"], ["conv"], "Conv", "conv0",
                        [attr_ints("kernel_shape", [1, 1]), attr_ints("strides", [320, 320])]))
        + f_bytes(1, node(["conv", "shape"], ["output0"], "Reshape", "reshape0"))
        + f_bytes(2, "tiny_yolo")
        + f_bytes(5, weights) + f_bytes(5, b) + f_bytes(5, shape)
        + f_bytes(11, value_info("images", [1, 3, 640, 640]))
        + f_bytes(12, value_info("output0", [1, 6, 4]))
    )
    model = f_varint(1, 7) + f_bytes(2, "hand") + f_bytes(7, graph) + f_bytes(8, f_bytes(1, "") + f_varint(2, 12))
    with open(path, "wb") as fh:
        fh.write(model)


if __name__ == "__main__":
    main(sys.argv[1], [320.0, 320.0, 100.0, 50.0, 0.9, 0.1])
