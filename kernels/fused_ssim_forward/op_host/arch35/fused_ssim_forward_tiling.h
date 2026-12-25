/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

#ifndef FUSED_SSIM_FORWARD_TILING_H
#define FUSED_SSIM_FORWARD_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedSsimForwardTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, B);
    TILING_DATA_FIELD_DEF(uint32_t, C);
    TILING_DATA_FIELD_DEF(uint32_t, H);
    TILING_DATA_FIELD_DEF(uint32_t, W);
    TILING_DATA_FIELD_DEF(uint32_t, windowSize);
    TILING_DATA_FIELD_DEF(uint32_t, hasMask);
    TILING_DATA_FIELD_DEF(uint32_t, tileH);
    TILING_DATA_FIELD_DEF(uint32_t, tileW);
    TILING_DATA_FIELD_DEF(uint32_t, workerNum);
    TILING_DATA_FIELD_DEF(uint32_t, ubSize);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FusedSsimForward, FusedSsimForwardTilingData)
} // namespace optiling

#endif // FUSED_SSIM_FORWARD_TILING_H
