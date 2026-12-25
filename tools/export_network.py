"""Rounds the feature network to 8-bit numbers for the browser, with the Robot Vision Engine:
python3 -m tools.export_network <folder of that repository> <file>"""

import io
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval

from features.network import FeatureNetwork
from study.recordings import SIZE, Recording

EXAMPLES = 48


def without_norms(network):
    """The same network with its norms and its division by 255 inside of the weights."""
    for block in list(network.modules()):
        if (
            isinstance(block, torch.nn.Sequential)
            and len(block) == 3
            and isinstance(block[1], torch.nn.BatchNorm2d)
        ):
            block[0], block[1] = fuse_conv_bn_eval(block[0], block[1]), torch.nn.Identity()
    network.fine[0][0].weight.data *= network.brightness
    network.brightness = None
    return network


def as_onnx(weights="models/features.pt"):
    network = FeatureNetwork().eval()
    network.load_state_dict(torch.load(weights, weights_only=True))
    file, (width, height) = io.BytesIO(), SIZE
    torch.onnx.export(
        without_norms(network),
        torch.zeros(1, 3, height, width),
        file,
        input_names=["images"],
        output_names=["points", "descriptors"],
        opset_version=13,
        dynamo=False,
    )
    return as_expected(onnx.load_from_string(file.getvalue())).SerializeToString()


def as_expected(model):
    """The engine wants constants in the list of weights, and two slices of its own for each corner
    of the input."""
    graph = model.graph
    for node in [node for node in graph.node if node.op_type == "Constant"]:
        graph.initializer.append(node.attribute[0].t)
        graph.initializer[-1].name = node.output[0]
        graph.node.remove(node)
    slices = [node for node in graph.node if node.op_type == "Slice"]
    shared = {node.output[0]: node for node in slices if node.input[0] == "images"}
    for number, node in enumerate(node for node in slices if node.input[0] in shared):
        own = onnx.NodeProto()
        own.CopyFrom(shared[node.input[0]])
        own.name = own.output[0] = node.input[0] = f"corner_{number}"
        graph.node.insert(0, own)
    for node in shared.values():
        graph.node.remove(node)
    return model


def example_pictures():
    """Pictures from two recordings, with the light and the blur of the ones that the network has to
    handle."""
    recordings = [Recording(name) for name in ("room", "office")]
    pictures = []
    for k, share in enumerate(np.linspace(0, 1, EXAMPLES)):
        recording = recordings[k % 2]
        color, _ = recording.read(recording.frames[int(share * (len(recording.frames) - 1))])
        pictures.append(color * (1.0 if k % 4 < 3 else 0.3))
    return np.array(pictures, np.float32)


def main(engine_folder, file):
    sys.path.append(engine_folder)
    import rve

    Path(file).write_bytes(rve.quantize(as_onnx(), example_pictures()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
