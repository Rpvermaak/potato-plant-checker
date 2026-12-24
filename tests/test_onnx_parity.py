import numpy as np
import onnxruntime as ort
import torch

from train import CLASSES, build_model, export_onnx


def test_onnx_matches_pytorch(tmp_path):
    model = build_model("mobilenet_v2", len(CLASSES), 0, 0.0).eval()
    x = np.random.default_rng(42).random((1, 3, 224, 224), dtype=np.float32)

    path = export_onnx(model, tmp_path / "m.onnx")
    sess = ort.InferenceSession(str(path))

    np.testing.assert_allclose(
        sess.run(None, {"input": x})[0],
        model(torch.from_numpy(x)).detach().numpy(),
        atol=1e-4,
    )