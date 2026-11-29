"""Check whether trainable weights changed between two saved checkpoints.

BatchNorm running statistics are reported separately: changing buffers alone does
not prove optimizer updates. No model construction or GPU is needed.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict

import torch


def component_name(name):
    if name.startswith("embedding."):
        return "text_embedding"
    if name.startswith("encoder."):
        return "encoder"
    if name.startswith(("decoder.prenet.", "decoder.prenet_proj.")):
        return "decoder_prenet"
    if name.startswith("decoder.mel_projection."):
        return "mel_projection"
    if name.startswith("decoder.gate_projection."):
        return "gate_projection"
    if name.startswith("decoder."):
        return "decoder"
    if name.startswith("postnet."):
        return "postnet"
    return "other"


def model_state(checkpoint):
    return {key.removeprefix("module."): value for key, value in checkpoint.get("model", checkpoint).items()}


def compare_weights(first, second):
    first, second = model_state(first), model_state(second)
    if first.keys() != second.keys():
        raise ValueError("Checkpoint model keys differ")
    groups = defaultdict(lambda: {"changed": 0, "total": 0, "max_delta": 0.0,
                                  "delta_squared": 0.0, "weight_squared": 0.0})
    changed_buffers = []
    for name, old in first.items():
        new = second[name]
        if old.shape != new.shape:
            raise ValueError(f"Shape differs: {name}")
        if not old.is_floating_point() or name.endswith(("running_mean", "running_var", "num_batches_tracked")):
            if not torch.equal(old, new):
                changed_buffers.append(name)
            continue
        old, new = old.double(), new.double()
        if not torch.isfinite(old).all() or not torch.isfinite(new).all():
            raise ValueError(f"Non-finite parameter: {name}")
        delta = new - old
        group = groups[component_name(name)]
        group["changed"] += int(torch.count_nonzero(delta))
        group["total"] += old.numel()
        group["max_delta"] = max(group["max_delta"], float(delta.abs().max()))
        group["delta_squared"] += float(delta.square().sum())
        group["weight_squared"] += float(old.square().sum())
    return dict(groups), changed_buffers


def optimizer_progress(checkpoint):
    steps = [float(value["step"]) for value in checkpoint.get("optimizer", {}).get("state", {}).values()
             if "step" in value]
    return (min(steps), max(steps)) if steps else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="Earlier checkpoint")
    parser.add_argument("second", help="Later checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(2)
    first = torch.load(args.first, map_location="cpu")
    second = torch.load(args.second, map_location="cpu")
    for label, checkpoint in (("FIRST", first), ("SECOND", second)):
        print(f"{label}: epoch={checkpoint.get('epoch')} global_step={checkpoint.get('global_step')} "
              f"Adam steps={optimizer_progress(checkpoint)} "
              f"AMP scale={checkpoint.get('scaler', {}).get('scale')}")
    groups, buffers = compare_weights(first, second)
    for name, values in groups.items():
        relative = math.sqrt(values["delta_squared"]) / max(math.sqrt(values["weight_squared"]), 1e-30)
        print(f"{name:18s} changed={values['changed']}/{values['total']} "
              f"max_abs_delta={values['max_delta']:.8g} relative_L2_delta={relative:.8g}")
    print(f"Changed buffers: {len(buffers)} (not counted as weight updates)")
    if not any(group["changed"] for group in groups.values()):
        print("WARNING: model weights are identical; compare optimizer steps and AMP skips.")
    else:
        print("Model weights differ. This proves parameter changes, not quality improvement.")


if __name__ == "__main__":
    main()
