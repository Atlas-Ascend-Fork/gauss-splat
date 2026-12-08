# coding=utf-8
# Adapted from
# https://github.com/nerfstudio-project/gsplat/blob/main/gsplat/strategy/default.py
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from typing import Any, Dict, Tuple, Union

import torch
import torch.nn as nn
from typing_extensions import Literal



def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='npu')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R


def register_sh_hook(param, start_idx=1, scale=20.0, is_channel_first=False):
    """为 sh 的高阶项注册梯度缩放 hook（支持通道优先布局）"""
    def grad_hook(grad):
        grad_scaled = grad.clone()
        if is_channel_first:
            grad_scaled[start_idx:, :, :] /= scale   # [K,3,N]
        else:
            grad_scaled[:, start_idx:, :] /= scale   # [N,K,3]
        return grad_scaled
    param.register_hook(grad_hook)
    return param


def _state_get(optimizer, param):
    """Identity-based state lookup (avoids Tensor.__eq__ bool ambiguity)."""
    for k, v in optimizer.state.items():
        if k is param:
            return v
    return None


def _state_del(optimizer, param):
    """Identity-based state deletion."""
    for k in list(optimizer.state.keys()):
        if k is param:
            del optimizer.state[k]
            return


def _state_set(optimizer, new_param, stored_state):
    """Set optimizer state for new_param."""
    optimizer.state[new_param] = stored_state

