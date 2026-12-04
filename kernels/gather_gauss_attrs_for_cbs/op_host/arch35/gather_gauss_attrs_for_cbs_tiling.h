#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GatherGaussAttrsForCbsTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);
    TILING_DATA_FIELD_DEF(uint32_t, taskNumPerLoop);
    TILING_DATA_FIELD_DEF(uint32_t, numTile);
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, cameraNum);
    TILING_DATA_FIELD_DEF(uint32_t, gaussNum);
    TILING_DATA_FIELD_DEF(uint32_t, tileSize);
    TILING_DATA_FIELD_DEF(uint32_t, imageWidth);
    TILING_DATA_FIELD_DEF(uint32_t, imageHeight);
    TILING_DATA_FIELD_DEF(uint64_t, ubTotalSize);
    TILING_DATA_FIELD_DEF(uint32_t, usePolynomial);
    TILING_DATA_FIELD_DEF(uint32_t, useTighterCulling);
    TILING_DATA_FIELD_DEF(uint32_t, useTightestCulling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GatherGaussAttrsForCbs, GatherGaussAttrsForCbsTilingData)
}