/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "densify_split_utils.h"
#include "densify_split_cube.h"
#include "densify_split_vec.h"


extern "C" __global__ __aicore__ void densify_split(GM_ADDR means, GM_ADDR quats, GM_ADDR raw_scales,
                                                    GM_ADDR raw_opacity, GM_ADDR scales, GM_ADDR opacity, GM_ADDR dc,
                                                    GM_ADDR sh, GM_ADDR features_do, GM_ADDR ro, GM_ADDR clone_mask,
                                                    GM_ADDR split_mask, GM_ADDR noise, GM_ADDR om, GM_ADDR oq,
                                                    GM_ADDR os, GM_ADDR oo, GM_ADDR odc, GM_ADDR osh, GM_ADDR odo,
                                                    GM_ADDR oro, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    GET_TILING_DATA(tiling_data, tiling);
    PipeBarrier<PIPE_ALL>();
    int n = tiling_data.n;
    int m = tiling_data.m;
    int clones = tiling_data.clones;
    int splits = tiling_data.splits;
    int kdc = tiling_data.kdc;
    int ksh = tiling_data.ksh;
    int kdo = tiling_data.kdo;
    int kro = tiling_data.kro;
    int fdc = tiling_data.fdc;
    int fsh = tiling_data.fsh;
    int fdo = tiling_data.fdo;
    int fro = tiling_data.fro;
    int blocks = tiling_data.blocks;
    int long_axis = tiling_data.long_axis;
    int edc = tiling_data.edc;
    int sample_cols = tiling_data.sample_cols;
    if ASCEND_IS_AIC {
        densify_split_cube(means, quats, raw_scales, raw_opacity, scales, opacity, dc, sh, features_do, ro, clone_mask,
                           split_mask, noise, om, oq, os, oo, odc, osh, odo, oro, workspace, n, m, clones, splits, kdc,
                           ksh, kdo, kro, fdc, fsh, fdo, fro, blocks, long_axis, edc, sample_cols);
    }
    if ASCEND_IS_AIV {
        densify_split_vec(means, quats, raw_scales, raw_opacity, scales, opacity, dc, sh, features_do, ro, clone_mask,
                          split_mask, noise, om, oq, os, oo, odc, osh, odo, oro, workspace, n, m, clones, splits, kdc,
                          ksh, kdo, kro, fdc, fsh, fdo, fro, blocks, long_axis, edc, sample_cols);
    }
}
