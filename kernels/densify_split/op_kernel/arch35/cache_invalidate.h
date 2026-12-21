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
#include "simt_api/device_functions.h"
#include "densify_split_utils.h"

__simt_vf__ __launch_bounds__(1) inline void invalidate_counts_lines(__gm__ int *counts, int total)
{
    for (int off = 0; off < total; off += CACHE_LINE_INTS) {
        asc_dcci_single((__gm__ void *)(counts + off));
    }
}

__simt_vf__ __launch_bounds__(1) inline void invalidate_bases_lines(__gm__ int *bases, int begin, int end, int blocks)
{
    int row0_start = begin - (begin % CACHE_LINE_INTS);
    for (int off = row0_start; off < end; off += CACHE_LINE_INTS) {
        asc_dcci_single((__gm__ void *)(bases + off));
    }
    int row1_begin = blocks + begin;
    int row1_start = row1_begin - (row1_begin % CACHE_LINE_INTS);
    for (int off = row1_start; off < blocks + end; off += CACHE_LINE_INTS) {
        asc_dcci_single((__gm__ void *)(bases + off));
    }
}
