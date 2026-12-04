#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "tensorutils.h"
#include "fully_fused_projection_bwd_cube.h"
#include "fully_fused_projection_bwd_vec.h"


extern "C" __global__ __aicore__ void fully_fused_projection_bwd_cbs(GM_ADDR means, GM_ADDR quats, GM_ADDR scales, GM_ADDR conics, GM_ADDR viewmats, GM_ADDR ks, GM_ADDR v_means2d_culling, GM_ADDR v_depths_culling, GM_ADDR v_conics_culling, GM_ADDR v_colors_culling, GM_ADDR v_opacities_culling, GM_ADDR v_vi_culling, GM_ADDR opacities_in_culling, GM_ADDR vi_culling, GM_ADDR sigma, GM_ADDR depths_culling, GM_ADDR compensations_or_ones, GM_ADDR dense_indices, GM_ADDR cnt_flat, GM_ADDR v_p_w, GM_ADDR v_quats, GM_ADDR v_scales, GM_ADDR v_colors, GM_ADDR v_opacities, GM_ADDR dL_dvi, GM_ADDR dL_dsigma, GM_ADDR v_viewmats, GM_ADDR v_ks, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tiling_data, tiling);
    PipeBarrier<PIPE_ALL>();
    int dense_g = tiling_data.dense_g;
    int slice_count = tiling_data.slice_count;
    int batch_count = tiling_data.batch_count;
    int camera_count = tiling_data.camera_count;
    int max_compact_count = tiling_data.max_compact_count;
    int chunk_stride = tiling_data.chunk_stride;
    int total_tasks = tiling_data.total_tasks;
    int scalar_one = tiling_data.scalar_one;
    int feature2 = tiling_data.feature2;
    int feature3 = tiling_data.feature3;
    int feature4 = tiling_data.feature4;
    int view_cols = tiling_data.view_cols;
    int k_cols = tiling_data.k_cols;
    int if_depth_correct = tiling_data.if_depth_correct;
    int image_width = tiling_data.image_width;
    int image_height = tiling_data.image_height;
    int color_dims = tiling_data.color_dims;
    if ASCEND_IS_AIC{
        fully_fused_projection_bwd_cube(means, quats, scales, conics, viewmats, ks, v_means2d_culling, v_depths_culling, v_conics_culling, v_colors_culling, v_opacities_culling, v_vi_culling, opacities_in_culling, vi_culling, sigma, depths_culling, compensations_or_ones, dense_indices, cnt_flat, v_p_w, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma, v_viewmats, v_ks, workspace, dense_g, slice_count, batch_count, camera_count, max_compact_count, chunk_stride, total_tasks, scalar_one, feature2, feature3, feature4, view_cols, k_cols, if_depth_correct, image_width, image_height, color_dims);
    }
    if ASCEND_IS_AIV{
        fully_fused_projection_bwd_vec(means, quats, scales, conics, viewmats, ks, v_means2d_culling, v_depths_culling, v_conics_culling, v_colors_culling, v_opacities_culling, v_vi_culling, opacities_in_culling, vi_culling, sigma, depths_culling, compensations_or_ones, dense_indices, cnt_flat, v_p_w, v_quats, v_scales, v_colors, v_opacities, dL_dvi, dL_dsigma, v_viewmats, v_ks, workspace, dense_g, slice_count, batch_count, camera_count, max_compact_count, chunk_stride, total_tasks, scalar_one, feature2, feature3, feature4, view_cols, k_cols, if_depth_correct, image_width, image_height, color_dims);
    }

}
