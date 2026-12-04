#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FullyFusedProjectionBwdCbsTilingData)
  TILING_DATA_FIELD_DEF(int32_t, dense_g);
  TILING_DATA_FIELD_DEF(int32_t, slice_count);
  TILING_DATA_FIELD_DEF(int32_t, batch_count);
  TILING_DATA_FIELD_DEF(int32_t, camera_count);
  TILING_DATA_FIELD_DEF(int32_t, max_compact_count);
  TILING_DATA_FIELD_DEF(int32_t, chunk_stride);
  TILING_DATA_FIELD_DEF(int32_t, total_tasks);
  TILING_DATA_FIELD_DEF(int32_t, scalar_one);
  TILING_DATA_FIELD_DEF(int32_t, feature2);
  TILING_DATA_FIELD_DEF(int32_t, feature3);
  TILING_DATA_FIELD_DEF(int32_t, feature4);
  TILING_DATA_FIELD_DEF(int32_t, view_cols);
  TILING_DATA_FIELD_DEF(int32_t, k_cols);
  TILING_DATA_FIELD_DEF(int32_t, if_depth_correct);
  TILING_DATA_FIELD_DEF(int32_t, image_width);
  TILING_DATA_FIELD_DEF(int32_t, image_height);
  TILING_DATA_FIELD_DEF(int32_t, color_dims);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FullyFusedProjectionBwdCbs, FullyFusedProjectionBwdCbsTilingData)
}
