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

__simt_vf__ __launch_bounds__(512) inline void stage_masks(__gm__ uint8_t *clone_mask, __gm__ uint8_t *split_mask,
                                                           __ubuf__ int *flags, int start, int count, int lanes)
{
    for (int lane = Simt::GetThreadIdx<0>(); lane < lanes; lane += Simt::GetThreadNum<0>()) {
        flags[lane] = 0;
        flags[896 + lane] = 0;
        if (lane < count) {
            flags[lane] = (int)(clone_mask[start + lane]);
            flags[896 + lane] = (int)(split_mask[start + lane]);
        }
    }
}
