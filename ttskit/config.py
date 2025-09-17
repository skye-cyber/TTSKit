import os
import logging
import onnxruntime as ort
from pathlib import Path
import torch


# os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU usage

# Suppress PyTorch logging
logging.getLogger("torch").setLevel(logging.ERROR)
device = "cuda" if torch.cuda.is_available() else "cpu"

base_dir = Path(__file__).parent

# Load ONNX model
onnx_model_path = base_dir / "models/tts-v0_19-int8.onnx"

defualt_output = os.path.expanduser('~/.cache/ttskit/')

os.makedirs(defualt_output, exist_ok=True)


def load_session():
    sess_opts = ort.SessionOptions()

    # 🧠 Set number of threads
    sess_opts.intra_op_num_threads = 4   # Adjust to your CPU core count
    sess_opts.inter_op_num_threads = 2

    # 🚀 Enable full graph optimization
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # ⚙️ Optional: extended optimizations (fuse extra ops)
    sess_opts.add_session_config_entry(
        "optimization.enable_gelu_approximation", "1")

    # 🖥 Use CPU provider only
    providers = ["CPUExecutionProvider"] if device == "cpu" else [
        "CUDAExecutionProvider"]

    ort_session = ort.InferenceSession(
        onnx_model_path,
        sess_options=sess_opts,
        providers=providers
    )
    return ort_session


# Load Voice only once
loaded = False

# Global voice cache
VOICEPACK = None
VOICEPACK_CACHE = {}

ort_session = load_session()
