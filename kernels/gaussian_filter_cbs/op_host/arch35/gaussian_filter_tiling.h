#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GaussianFilterCbsTilingData)
  TILING_DATA_FIELD_DEF(int32_t, B);
  TILING_DATA_FIELD_DEF(int32_t, C);
  TILING_DATA_FIELD_DEF(int32_t, N);
  TILING_DATA_FIELD_DEF(float, width);
  TILING_DATA_FIELD_DEF(float, height);
  TILING_DATA_FIELD_DEF(float, near_plane);
  TILING_DATA_FIELD_DEF(float, far_plane);
  TILING_DATA_FIELD_DEF(float, if_depth_correct);
  TILING_DATA_FIELD_DEF(int32_t, color_dims);
  TILING_DATA_FIELD_DEF(int32_t, sigma_len);
  TILING_DATA_FIELD_DEF(int32_t, M);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GaussianFilterCbs, GaussianFilterCbsTilingData)
}
