/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KERNELS_COMMON_SH_DEGREE_H_
#define KERNELS_COMMON_SH_DEGREE_H_

#include <cstdint>

#include "op_common/log/log.h"

namespace gsplat_sh {
// The AscendC kernels only implement SH levels 0..4 (i.e. up to (4+1)^2 = 25 bases).
constexpr int64_t kMaxDegree = 4;

inline bool IsValidDegree(int64_t degree)
{
    return degree >= 0 && degree <= kMaxDegree;
}

// Returns false and logs the invalid value; caller maps it to ge::GRAPH_FAILED.
inline bool CheckDegree(const char *nodeName, int64_t degree)
{
    if (IsValidDegree(degree)) {
        return true;
    }
    OP_LOGE(nodeName, "sh degree must be in [0, %lld], got %lld",
        static_cast<long long>(kMaxDegree), static_cast<long long>(degree));
    return false;
}
} // namespace gsplat_sh

#endif // KERNELS_COMMON_SH_DEGREE_H_
