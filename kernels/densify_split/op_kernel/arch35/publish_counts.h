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
#include "simt_api/device_sync_functions.h"

__simt_vf__ __launch_bounds__(128) inline void publish_counts(__ubuf__ int *ranks, __gm__ int *counts, int block,
                                                              int blocks, int count)
{
    for (int row = Simt::GetThreadIdx<0>(); row < 2; row += Simt::GetThreadNum<0>()) {
        counts[row * blocks + block] = ranks[(row * 896 + count) - 1];
    }
    asc_threadfence();
}
