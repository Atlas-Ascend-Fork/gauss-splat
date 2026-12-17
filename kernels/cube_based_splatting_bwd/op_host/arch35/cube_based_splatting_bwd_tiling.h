#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(CubeBasedSplattingBwdTilingData)
  TILING_DATA_FIELD_DEF(int32_t, batch_size);
  TILING_DATA_FIELD_DEF(int32_t, camera_num);
  TILING_DATA_FIELD_DEF(int32_t, num_tile);
  TILING_DATA_FIELD_DEF(int32_t, gauss_num);
  TILING_DATA_FIELD_DEF(int32_t, total_gauss_all_tiles);
  TILING_DATA_FIELD_DEF(int32_t, tile_size);
  TILING_DATA_FIELD_DEF(int32_t, render_channel_num);
  TILING_DATA_FIELD_DEF(int32_t, use_weight_loss);
  TILING_DATA_FIELD_DEF(int32_t, weight_dim);
  TILING_DATA_FIELD_DEF(int32_t, lb_sched_dim);
  TILING_DATA_FIELD_DEF(int32_t, vector_core_num);
  TILING_DATA_FIELD_DEF(int32_t, cal_pixel);
  TILING_DATA_FIELD_DEF(int32_t, render_channel_num_plus_one);
  TILING_DATA_FIELD_DEF(int32_t, accuracy_backward);
  TILING_DATA_FIELD_DEF(float, weight_background);
  TILING_DATA_FIELD_DEF(int32_t, use_alpha_grad);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(CubeBasedSplattingBwd, CubeBasedSplattingBwdTilingData)
}
