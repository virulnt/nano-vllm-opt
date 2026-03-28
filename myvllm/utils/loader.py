import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                # GPTQ W4A16 checkpoint：对称 + desc_act=False，qzeros/g_idx 不需要
                if weight_name.endswith((".qzeros", ".g_idx")):
                    continue
                # GPTQ 后缀归一化到 nano 的参数名；张量取值仍用原始 key
                if weight_name.endswith(".qweight"):
                    param_target = weight_name[: -len(".qweight")] + ".weight"
                elif weight_name.endswith(".scales"):
                    param_target = weight_name[: -len(".scales")] + ".weight_scale"
                else:
                    param_target = weight_name
                for k in packed_modules_mapping:
                    if k in param_target:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = param_target.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(param_target)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
