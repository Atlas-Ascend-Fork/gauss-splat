/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "densify_split_utils.h"
#include "geometry_vf.h"
#include "prefix_vf.h"

__aicore__ inline void densify_split_cube(GM_ADDR means_, GM_ADDR quats_, GM_ADDR raw_scales_, GM_ADDR raw_opacity_,
                                          GM_ADDR scales_, GM_ADDR opacity_, GM_ADDR dc_, GM_ADDR sh_,
                                          GM_ADDR features_do_, GM_ADDR ro_, GM_ADDR clone_mask_, GM_ADDR split_mask_,
                                          GM_ADDR noise_, GM_ADDR om_, GM_ADDR oq_, GM_ADDR os_, GM_ADDR oo_,
                                          GM_ADDR odc_, GM_ADDR osh_, GM_ADDR odo_, GM_ADDR oro_, GM_ADDR workspace,
                                          int n, int m, int clones, int splits, int kdc, int ksh, int kdo, int kro,
                                          int fdc, int fsh, int fdo, int fro, int blocks, int long_axis, int edc,
                                          int sample_cols)
{
    TPipe pipe;
    // END: Auto inserted buffers/events/GMTensors
    // ----- User's codes start from here -----
    DBuff<float, TPosition::VECCALC> tile;
    tile.Init(17 * 896);
    DBuff<float, TPosition::VECCALC> result;
    result.Init(10 * 896);
    LocalTensor<int> flags = AllocateLocalTensor<TPosition::VECCALC, int>(2 * 896);
    LocalTensor<int> ranks = AllocateLocalTensor<TPosition::VECCALC, int>(2 * 896);

    // Auto generated code. Readability is not guaranteed.
}
