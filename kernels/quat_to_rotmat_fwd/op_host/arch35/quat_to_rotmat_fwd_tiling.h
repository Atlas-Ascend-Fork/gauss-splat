/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QUAT_TO_ROTMAT_FWD_TILING_H
#define QUAT_TO_ROTMAT_FWD_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// TilingKey 1 only (MicroAPI register-resident, regbase): tiling parameters shared by fwd/bwd.
BEGIN_TILING_DATA_DEF(QuatToRotmatFwdTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSizeNum);      // B: number of batches, looped inside the kernel
    TILING_DATA_FIELD_DEF(uint32_t, gaussianNum);       // N: samples per batch = channel plane length
    TILING_DATA_FIELD_DEF(uint32_t, taskNumPerScore);   // blocks of a short core
    TILING_DATA_FIELD_DEF(uint32_t, taskNumPerLcore);   // blocks of a long core = taskNumPerScore + 1
    TILING_DATA_FIELD_DEF(uint32_t, numLcore);          // number of long cores
    TILING_DATA_FIELD_DEF(int32_t, taskNumPerLoop);     // T: samples per tile (multiple of 64, adaptive)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(QuatToRotmatFwd, QuatToRotmatFwdTilingData)
}

#endif
