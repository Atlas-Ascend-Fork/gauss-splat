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
#include "simt_api/device_sync_functions.h"

__simt_vf__ __launch_bounds__(128) inline void prefix_block_counts(__gm__ int *counts, __gm__ int *bases, int blocks)
{
    if (Simt::GetThreadIdx<0>() == 0) {
        for (int row = 0; row < 2; row++) {
            int running = 0;
            for (int block = 0; block < blocks; block++) {
                int value = counts[row * blocks + block];
                bases[row * blocks + block] = running;
                running = running + value;
            }
        }
    }
    asc_threadfence();
}
