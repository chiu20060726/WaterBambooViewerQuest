import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import wb_common as W
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto
# 1) micro-test: ORT Sigmoid on logits around -12.7 (scores ~3e-6)
x = np.linspace(-12.8, -12.6, 9, dtype=np.float32)
g = helper.make_graph([helper.make_node("Sigmoid", ["x"], ["y"])], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [9])],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, [9])])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
y = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
exact = 1 / (1 + np.exp(-x.astype(np.float64)))
for a, b, c in zip(x, y, exact): print(f"x={a:.4f} ort={b:.9e} exact={c:.9e} relerr={abs(b-c)/c:.2e}")
print("ORT sigmoid(-20) =", ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": np.full(9, -20, np.float32)})[0][0], " exact =", 1/(1+np.exp(20)))
