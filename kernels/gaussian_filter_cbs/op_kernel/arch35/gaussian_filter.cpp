#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "tensorutils.h"
#include "gaussian_filter_cube.h"
#include "gaussian_filter_vec.h"


extern "C" __global__ __aicore__ void gaussian_filter_cbs(GM_ADDR means, GM_ADDR colors, GM_ADDR quats, GM_ADDR scales, GM_ADDR det, GM_ADDR depths, GM_ADDR means2d, GM_ADDR radius_in, GM_ADDR conics, GM_ADDR covars2d, GM_ADDR opacities, GM_ADDR compensations, GM_ADDR vi, GM_ADDR sigma, GM_ADDR means_culling, GM_ADDR colors_culling, GM_ADDR quats_culling, GM_ADDR scales_culling, GM_ADDR means2d_culling, GM_ADDR depths_culling, GM_ADDR radius_culling, GM_ADDR covars2d_culling, GM_ADDR conics_culling, GM_ADDR opacities_culling, GM_ADDR vi_culling, GM_ADDR compensations_culling, GM_ADDR filter_float, GM_ADDR cnt_float, GM_ADDR dense_indices, GM_ADDR proj_filter_packed, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tiling_data, tiling);
    PipeBarrier<PIPE_ALL>();
    int B = tiling_data.B;
    int C = tiling_data.C;
    int N = tiling_data.N;
    float width = tiling_data.width;
    float height = tiling_data.height;
    float near_plane = tiling_data.near_plane;
    float far_plane = tiling_data.far_plane;
    float if_depth_correct = tiling_data.if_depth_correct;
    int color_dims = tiling_data.color_dims;
    int sigma_len = tiling_data.sigma_len;
    int M = tiling_data.M;
    if ASCEND_IS_AIC{
        gaussian_filter_cube(means, colors, quats, scales, det, depths, means2d, radius_in, conics, covars2d, opacities, compensations, vi, sigma, means_culling, colors_culling, quats_culling, scales_culling, means2d_culling, depths_culling, radius_culling, covars2d_culling, conics_culling, opacities_culling, vi_culling, compensations_culling, filter_float, cnt_float, dense_indices, proj_filter_packed, workspace, B, C, N, width, height, near_plane, far_plane, if_depth_correct, color_dims, sigma_len, M);
    }
    if ASCEND_IS_AIV{
        gaussian_filter_vec(means, colors, quats, scales, det, depths, means2d, radius_in, conics, covars2d, opacities, compensations, vi, sigma, means_culling, colors_culling, quats_culling, scales_culling, means2d_culling, depths_culling, radius_culling, covars2d_culling, conics_culling, opacities_culling, vi_culling, compensations_culling, filter_float, cnt_float, dense_indices, proj_filter_packed, workspace, B, C, N, width, height, near_plane, far_plane, if_depth_correct, color_dims, sigma_len, M);
    }

}
