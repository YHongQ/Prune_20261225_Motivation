"""阶段三多进程评估工作端：缓存状态字典并批量评估端点与插值系数。"""
import os
from collections import OrderedDict

import torch

from .data import test_tensors
from .io import load_prune_state
from .metrics import alpha_key, state_accuracy
from .pruning import union_interpolate_state_dicts
from .registry import build_model, build_topology, get_dataset_spec
from .utils import device_summary, resolve_device

_WORKER: dict = {}
CACHE_SIZE = 8


def init_worker(config: dict, device_str: str, batch_size: int,
                threads: int, max_test_samples: int = 0) -> None:
    torch.set_num_threads(max(1, int(threads)))
    spec = get_dataset_spec(config)
    bundle = spec.builder(config)
    tensors = test_tensors(bundle, int(max_test_samples))
    device = resolve_device(device_str, allow_cpu=True)
    info = device_summary(device)
    print(f"[阶段三工作进程 pid={os.getpid()}] 设备={info['device']} "
          f"({info['gpu_name']}) | 测试样本={len(tensors['X'])}", flush=True)
    model = build_model(config)
    topology = build_topology(model, str(config["model"]["name"]))
    _WORKER.clear()
    _WORKER.update({
        "x": tensors["X"], "y": tensors["Y"], "device": device,
        "model": model.to(device).eval(), "topology": topology,
        "batch_size": int(batch_size), "cache": OrderedDict(),
    })


def _cached_state(path: str):
    cache = _WORKER["cache"]
    if path in cache:
        cache.move_to_end(path)
        return cache[path]
    state_dict, keep, _ = load_prune_state(path)
    cache[path] = (state_dict, keep)
    while len(cache) > CACHE_SIZE:
        cache.popitem(last=False)
    return cache[path]


def eval_task(task: dict) -> dict:
    model, device = _WORKER["model"], _WORKER["device"]
    x, y, batch_size = _WORKER["x"], _WORKER["y"], _WORKER["batch_size"]
    if task["kind"] == "endpoint":
        state_dict, _ = _cached_state(task["state"])
        return {"key": task["key"],
                "acc": state_accuracy(model, state_dict, x, y, device, batch_size)}
    sd_a, keep_a = _cached_state(task["state_a"])
    sd_b, keep_b = _cached_state(task["state_b"])
    topology = _WORKER["topology"]
    accs = {}
    for alpha in task["alphas"]:
        interpolated = union_interpolate_state_dicts(
            sd_a, sd_b, keep_a, keep_b, float(alpha), topology
        )
        accs[alpha_key(alpha)] = state_accuracy(
            model, interpolated, x, y, device, batch_size
        )
    return {"key": task["key"], "accs": accs}
