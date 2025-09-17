import json
import os
import os.path as osp
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..istftnet import AdaIN1d, Decoder
from munch import Munch
from ..plbert import load_plbert
from torch.nn.utils import spectral_norm, weight_norm
import onnx
import onnxruntime as ort


class LinearNorm(torch.nn.Module):
    def __init__(self, in_dim, out_dim, bias=True, w_init_gain="linear"):
        super(LinearNorm, self).__init__()
        self.linear_layer = torch.nn.Linear(in_dim, out_dim, bias=bias)

        torch.nn.init.xavier_uniform_(
            self.linear_layer.weight, gain=torch.nn.init.calculate_gain(
                w_init_gain)
        )

    def forward(self, x):
        return self.linear_layer(x)


class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)


class TextEncoder(nn.Module):
    def __init__(self, channels, kernel_size, depth, n_symbols, actv=nn.LeakyReLU(0.2)):
        super().__init__()
        self.embedding = nn.Embedding(n_symbols, channels)

        padding = (kernel_size - 1) // 2
        self.cnn = nn.ModuleList()
        for _ in range(depth):
            self.cnn.append(
                nn.Sequential(
                    weight_norm(
                        nn.Conv1d(
                            channels, channels, kernel_size=kernel_size, padding=padding
                        )
                    ),
                    LayerNorm(channels),
                    actv,
                    nn.Dropout(0.2),
                )
            )

        self.lstm = nn.LSTM(
            channels, channels // 2, 1, batch_first=True, bidirectional=True
        )

    def forward(self, x, input_lengths, m):
        x = self.embedding(x)
        x = x.transpose(1, 2)
        m = m.to(input_lengths.device).unsqueeze(1)
        x.masked_fill_(m, 0.0)

        for c in self.cnn:
            x = c(x)
            x.masked_fill_(m, 0.0)

        x = x.transpose(1, 2)

        # ONNX-compatible sequence packing
        sorted_lengths, sorted_idx = torch.sort(input_lengths, descending=True)
        x_sorted = x[sorted_idx]

        packed_x = nn.utils.rnn.pack_padded_sequence(
            x_sorted, sorted_lengths.cpu().numpy(), batch_first=True
        )

        self.lstm.flatten_parameters()
        packed_output, _ = self.lstm(packed_x)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True)

        # Restore original order
        _, original_idx = torch.sort(sorted_idx)
        x = output[original_idx]

        x = x.transpose(-1, -2)
        max_len = m.shape[-1]
        if x.shape[-1] < max_len:
            x_pad = torch.zeros(
                x.shape[0], x.shape[1], max_len, device=x.device)
            x_pad[:, :, :x.shape[-1]] = x
            x = x_pad
        else:
            x = x[:, :, :max_len]

        x.masked_fill_(m, 0.0)
        return x


class UpSample1d(nn.Module):
    def __init__(self, layer_type):
        super().__init__()
        self.layer_type = layer_type

    def forward(self, x):
        if self.layer_type == "none":
            return x
        else:
            return F.interpolate(x, scale_factor=2, mode="nearest")


class AdainResBlk1d(nn.Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        style_dim=64,
        actv=nn.LeakyReLU(0.2),
        upsample="none",
        dropout_p=0.0,
    ):
        super().__init__()
        self.actv = actv
        self.upsample_type = upsample
        self.upsample = UpSample1d(upsample)
        self.learned_sc = dim_in != dim_out
        self._build_weights(dim_in, dim_out, style_dim)
        self.dropout = nn.Dropout(dropout_p)

        if upsample == "none":
            self.pool = nn.Identity()
        else:
            self.pool = weight_norm(
                nn.ConvTranspose1d(
                    dim_in,
                    dim_in,
                    kernel_size=3,
                    stride=2,
                    groups=dim_in,
                    padding=1,
                    output_padding=1,
                )
            )

    def _build_weights(self, dim_in, dim_out, style_dim):
        self.conv1 = weight_norm(nn.Conv1d(dim_in, dim_out, 3, 1, 1))
        self.conv2 = weight_norm(nn.Conv1d(dim_out, dim_out, 3, 1, 1))
        self.norm1 = AdaIN1d(style_dim, dim_in)
        self.norm2 = AdaIN1d(style_dim, dim_out)
        if self.learned_sc:
            self.conv1x1 = weight_norm(
                nn.Conv1d(dim_in, dim_out, 1, 1, 0, bias=False))

    def _shortcut(self, x):
        x = self.upsample(x)
        if self.learned_sc:
            x = self.conv1x1(x)
        return x

    def _residual(self, x, s):
        x = self.norm1(x, s)
        x = self.actv(x)
        x = self.pool(x)
        x = self.conv1(self.dropout(x))
        x = self.norm2(x, s)
        x = self.actv(x)
        x = self.conv2(self.dropout(x))
        return x

    def forward(self, x, s):
        out = self._residual(x, s)
        out = (out + self._shortcut(x)) / np.sqrt(2)
        return out


class AdaLayerNorm(nn.Module):
    def __init__(self, style_dim, channels, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.fc = nn.Linear(style_dim, channels * 2)

    def forward(self, x, s):
        x = x.transpose(-1, -2)
        x = x.transpose(1, -1)

        h = self.fc(s)
        h = h.view(h.size(0), h.size(1), 1)
        gamma, beta = torch.chunk(h, chunks=2, dim=1)
        gamma, beta = gamma.transpose(1, -1), beta.transpose(1, -1)

        x = F.layer_norm(x, (self.channels,), eps=self.eps)
        x = (1 + gamma) * x + beta
        return x.transpose(1, -1).transpose(-1, -2)


class ProsodyPredictor(nn.Module):
    def __init__(self, style_dim, d_hid, nlayers, max_dur=50, dropout=0.1):
        super().__init__()

        self.text_encoder = DurationEncoder(
            sty_dim=style_dim, d_model=d_hid, nlayers=nlayers, dropout=dropout
        )

        self.lstm = nn.LSTM(
            d_hid + style_dim, d_hid // 2, 1, batch_first=True, bidirectional=True
        )
        self.duration_proj = LinearNorm(d_hid, max_dur)

        self.shared = nn.LSTM(
            d_hid + style_dim, d_hid // 2, 1, batch_first=True, bidirectional=True
        )
        self.F0 = nn.ModuleList()
        self.F0.append(AdainResBlk1d(
            d_hid, d_hid, style_dim, dropout_p=dropout))
        self.F0.append(
            AdainResBlk1d(
                d_hid, d_hid // 2, style_dim, upsample=True, dropout_p=dropout
            )
        )
        self.F0.append(
            AdainResBlk1d(d_hid // 2, d_hid // 2, style_dim, dropout_p=dropout)
        )

        self.N = nn.ModuleList()
        self.N.append(AdainResBlk1d(
            d_hid, d_hid, style_dim, dropout_p=dropout))
        self.N.append(
            AdainResBlk1d(
                d_hid, d_hid // 2, style_dim, upsample=True, dropout_p=dropout
            )
        )
        self.N.append(
            AdainResBlk1d(d_hid // 2, d_hid // 2, style_dim, dropout_p=dropout)
        )

        self.F0_proj = nn.Conv1d(d_hid // 2, 1, 1, 1, 0)
        self.N_proj = nn.Conv1d(d_hid // 2, 1, 1, 1, 0)

    def forward(self, texts, style, text_lengths, alignment, m):
        d = self.text_encoder(texts, style, text_lengths, m)

        # ONNX-compatible sequence processing
        input_lengths = text_lengths.cpu().numpy()
        sorted_lengths, sorted_idx = torch.sort(text_lengths, descending=True)
        d_sorted = d[sorted_idx]
        m_sorted = m[sorted_idx] if m is not None else None

        packed_d = nn.utils.rnn.pack_padded_sequence(
            d_sorted, sorted_lengths.cpu().numpy(), batch_first=True
        )

        self.lstm.flatten_parameters()
        packed_x, _ = self.lstm(packed_d)
        x, _ = nn.utils.rnn.pad_packed_sequence(packed_x, batch_first=True)

        # Restore original order
        _, original_idx = torch.sort(sorted_idx)
        x = x[original_idx]

        duration = self.duration_proj(
            nn.functional.dropout(x, 0.5, training=self.training)
        )

        en = d.transpose(-1, -2) @ alignment

        return duration.squeeze(-1), en


class DurationEncoder(nn.Module):
    def __init__(self, sty_dim, d_model, nlayers, dropout=0.1):
        super().__init__()
        self.lstms = nn.ModuleList()
        for _ in range(nlayers):
            self.lstms.append(
                nn.LSTM(
                    d_model + sty_dim,
                    d_model // 2,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                    dropout=dropout,
                )
            )
            self.lstms.append(AdaLayerNorm(sty_dim, d_model))

        self.dropout = dropout
        self.d_model = d_model
        self.sty_dim = sty_dim

    def forward(self, x, style, text_lengths, m):
        masks = m.to(text_lengths.device)

        x = x.permute(2, 0, 1)
        s = style.expand(x.shape[0], x.shape[1], -1)
        x = torch.cat([x, s], axis=-1)
        x.masked_fill_(masks.unsqueeze(-1).transpose(0, 1), 0.0)

        x = x.transpose(0, 1)
        input_lengths = text_lengths.cpu().numpy()
        x = x.transpose(-1, -2)

        for block in self.lstms:
            if isinstance(block, AdaLayerNorm):
                x = block(x.transpose(-1, -2), style).transpose(-1, -2)
                x = torch.cat([x, s.permute(1, -1, 0)], axis=1)
                x.masked_fill_(masks.unsqueeze(-1).transpose(-1, -2), 0.0)
            else:
                x = x.transpose(-1, -2)
                # ONNX-compatible sequence packing
                sorted_lengths, sorted_idx = torch.sort(
                    text_lengths, descending=True)
                x_sorted = x[sorted_idx]

                packed_x = nn.utils.rnn.pack_padded_sequence(
                    x_sorted, sorted_lengths.cpu().numpy(), batch_first=True
                )

                block.flatten_parameters()
                packed_output, _ = block(packed_x)
                output, _ = nn.utils.rnn.pad_packed_sequence(
                    packed_output, batch_first=True)

                _, original_idx = torch.sort(sorted_idx)
                x = output[original_idx]

                x = F.dropout(x, p=self.dropout, training=self.training)
                x = x.transpose(-1, -2)

        return x.transpose(-1, -2)


class ONNXModelWrapper:
    """Wrapper class for ONNX model inference"""

    def __init__(self, onnx_path, device='cpu'):
        self.session = ort.InferenceSession(onnx_path,
                                            providers=['CPUExecutionProvider'] if device == 'cpu'
                                            else ['CUDAExecutionProvider'])
        self.input_names = [input.name for input in self.session.get_inputs()]
        self.output_names = [
            output.name for output in self.session.get_outputs()]

    def __call__(self, *inputs):
        # Convert inputs to numpy arrays
        input_dict = {}
        for i, (name, value) in enumerate(zip(self.input_names, inputs)):
            if torch.is_tensor(value):
                input_dict[name] = value.cpu().numpy()
            else:
                input_dict[name] = value

        # Run inference
        outputs = self.session.run(self.output_names, input_dict)

        # Convert outputs back to tensors
        return [torch.from_numpy(output) for output in outputs]


def export_to_onnx(model, sample_inputs, output_path, opset_version=14):
    """Export PyTorch model to ONNX format"""
    model.eval()

    # Export each component separately
    for component_name, component_model in model.items():
        component_output_path = f"{output_path}_{component_name}.onnx"

        # Get sample inputs for this component
        component_inputs = sample_inputs.get(component_name, [])

        # Export with dynamic axes for sequence lengths
        dynamic_axes = {}
        for i, input_tensor in enumerate(component_inputs):
            if input_tensor.dim() > 1:  # Assume sequences have dynamic length
                dynamic_axes[f"input_{i}"] = {
                    0: "batch_size", 1: "sequence_length"}

        torch.onnx.export(
            component_model,
            tuple(component_inputs),
            component_output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=[f"input_{i}" for i in range(len(component_inputs))],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            verbose=False
        )

        print(f"Exported {component_name} to {component_output_path}")


def build_onnx_model(onnx_dir, device):
    """Build model from ONNX files instead of PyTorch checkpoints"""
    config = Path(__file__).parent / "config.json"
    assert config.exists(
    ), f"Config path incorrect: config.json not found at {config}"

    with open(config, "r") as r:
        args = recursive_munch(json.load(r))

    # Load ONNX models
    model_components = {}

    for component in ['bert_encoder', 'predictor', 'decoder', 'text_encoder']:
        onnx_path = osp.join(onnx_dir, f"model_{component}.onnx")
        if osp.exists(onnx_path):
            model_components[component] = ONNXModelWrapper(onnx_path, device)
        else:
            print(
                f"Warning: ONNX file for {component} not found at {onnx_path}")

    # BERT might need special handling since it's typically from HuggingFace
    # You might want to keep the original BERT or export it separately
    bert = load_plbert().to(device).eval()
    model_components['bert'] = bert

    return Munch(**model_components)


def recursive_munch(d):
    if isinstance(d, dict):
        return Munch((k, recursive_munch(v)) for k, v in d.items())
    elif isinstance(d, list):
        return [recursive_munch(v) for v in d]
    else:
        return d


class StudentModel(nn.Module):
    def __init__(self, num_tokens=178, n_mels=80):
        super().__init__()
        self.embed = nn.Embedding(num_tokens, 128)
        self.lstm = nn.LSTM(128, 256, num_layers=2, batch_first=True)
        self.proj = nn.Linear(256, n_mels)

    def forward(self, tokens):
        x = self.embed(tokens)
        x, _ = self.lstm(x)
        x = self.proj(x)
        return x
