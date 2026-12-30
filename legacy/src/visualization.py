from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .model import PROBE_MODULES


@torch.no_grad()
def capture_probe_feature_batch(model, images: torch.Tensor, layer_name: str,
                                device: torch.device) -> torch.Tensor:
    """提取一批样本在指定探测层的激活，形状为 [N, C, H, W] 或 [N, C]。"""
    modules = dict(model.named_modules())
    captured = {}
    module = modules[PROBE_MODULES[layer_name]]

    def hook(_module, _inputs, output):
        captured["activation"] = output.detach().cpu()

    handle = module.register_forward_hook(hook)
    try:
        model.eval()
        model(images.to(device))
    finally:
        handle.remove()
    if "activation" not in captured:
        raise RuntimeError(f"Could not capture feature map for {layer_name}.")
    return captured["activation"]


@torch.no_grad()
def capture_probe_feature(model, image: torch.Tensor, layer_name: str,
                          device: torch.device) -> torch.Tensor:
    return capture_probe_feature_batch(model, image.unsqueeze(0), layer_name, device)[0]


def save_merge_feature_figure(before: torch.Tensor, after: torch.Tensor,
                              metadata: dict, path: str, max_donors: int = 4):
    """Show donor maps, recipient maps before merge, and recipient maps after merge."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    donors = metadata.get("removed_indices", [])[:max_donors]
    plan = metadata.get("merge_plan", {})
    mapping = metadata.get("old_to_new", {})
    pairs = []
    for donor in donors:
        targets = plan.get(str(donor), [])
        if not targets:
            continue
        recipient = int(targets[0][0])
        pairs.append((donor, recipient))
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 3, figsize=(8, 2.6 * len(pairs)))
    if len(pairs) == 1:
        axes = np.asarray([axes])
    for row, (donor, recipient) in enumerate(pairs):
        new_index = mapping.get(str(recipient), mapping.get(recipient))
        axes[row, 0].imshow(before[donor].numpy(), cmap="magma")
        axes[row, 0].set_title(f"Removed channel {donor}")
        axes[row, 1].imshow(before[recipient].numpy(), cmap="magma")
        axes[row, 1].set_title(f"Recipient {recipient} before")
        if new_index is not None and int(new_index) < after.shape[0]:
            axes[row, 2].imshow(after[int(new_index)].numpy(), cmap="magma")
            axes[row, 2].set_title(f"Recipient {recipient} after")
        else:
            axes[row, 2].set_axis_off()
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Feature maps before and after structured pruning/merging")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
