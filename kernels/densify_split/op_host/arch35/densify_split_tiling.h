/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(DensifySplitTilingData)
TILING_DATA_FIELD_DEF(int32_t, n);
TILING_DATA_FIELD_DEF(int32_t, m);
TILING_DATA_FIELD_DEF(int32_t, clones);
TILING_DATA_FIELD_DEF(int32_t, splits);
TILING_DATA_FIELD_DEF(int32_t, kdc);
TILING_DATA_FIELD_DEF(int32_t, ksh);
TILING_DATA_FIELD_DEF(int32_t, kdo);
TILING_DATA_FIELD_DEF(int32_t, kro);
TILING_DATA_FIELD_DEF(int32_t, fdc);
TILING_DATA_FIELD_DEF(int32_t, fsh);
TILING_DATA_FIELD_DEF(int32_t, fdo);
TILING_DATA_FIELD_DEF(int32_t, fro);
TILING_DATA_FIELD_DEF(int32_t, blocks);
TILING_DATA_FIELD_DEF(int32_t, long_axis);
TILING_DATA_FIELD_DEF(int32_t, edc);
TILING_DATA_FIELD_DEF(int32_t, sample_cols);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DensifySplit, DensifySplitTilingData)
} // namespace optiling
