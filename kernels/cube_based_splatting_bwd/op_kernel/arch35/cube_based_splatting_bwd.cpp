#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "tensorutils.h"
#include "cube_based_splatting_bwd_cube.h"
#include "cube_based_splatting_bwd_vec.h"


extern "C" __global__ __aicore__ void cube_based_splatting_bwd(GM_ADDR d_color_norm, GM_ADDR render_color, GM_ADDR gs_duplicated_features, GM_ADDR gs_duplicated_rgbd, GM_ADDR tile_gs_num, GM_ADDR tile_gs_start_pos, GM_ADDR sort_gather_gauss_idx, GM_ADDR lb_sched, GM_ADDR v_weight, GM_ADDR bg_color, GM_ADDR opacity, GM_ADDR vi, GM_ADDR v_alpha, GM_ADDR d_gs, GM_ADDR d_opacity, GM_ADDR d_vi, GM_ADDR alpha_max_out, GM_ADDR grad_abs_out, GM_ADDR d_weight_background, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tiling_data, tiling);
    PipeBarrier<PIPE_ALL>();
    int batch_size = tiling_data.batch_size;
    int camera_num = tiling_data.camera_num;
    int num_tile = tiling_data.num_tile;
    int gauss_num = tiling_data.gauss_num;
    int total_gauss_all_tiles = tiling_data.total_gauss_all_tiles;
    int tile_size = tiling_data.tile_size;
    int render_channel_num = tiling_data.render_channel_num;
    int use_weight_loss = tiling_data.use_weight_loss;
    int weight_dim = tiling_data.weight_dim;
    int lb_sched_dim = tiling_data.lb_sched_dim;
    int vector_core_num = tiling_data.vector_core_num;
    int cal_pixel = tiling_data.cal_pixel;
    int render_channel_num_plus_one = tiling_data.render_channel_num_plus_one;
    int accuracy_backward = tiling_data.accuracy_backward;
    float weight_background = tiling_data.weight_background;
    int use_alpha_grad = tiling_data.use_alpha_grad;
    if ASCEND_IS_AIC{
        cube_based_splatting_bwd_cube(d_color_norm, render_color, gs_duplicated_features, gs_duplicated_rgbd, tile_gs_num, tile_gs_start_pos, sort_gather_gauss_idx, lb_sched, v_weight, bg_color, opacity, vi, v_alpha, d_gs, d_opacity, d_vi, alpha_max_out, grad_abs_out, d_weight_background, workspace, batch_size, camera_num, num_tile, gauss_num, total_gauss_all_tiles, tile_size, render_channel_num, use_weight_loss, weight_dim, lb_sched_dim, vector_core_num, cal_pixel, render_channel_num_plus_one, accuracy_backward, weight_background, use_alpha_grad);
    }
    if ASCEND_IS_AIV{
        cube_based_splatting_bwd_vec(d_color_norm, render_color, gs_duplicated_features, gs_duplicated_rgbd, tile_gs_num, tile_gs_start_pos, sort_gather_gauss_idx, lb_sched, v_weight, bg_color, opacity, vi, v_alpha, d_gs, d_opacity, d_vi, alpha_max_out, grad_abs_out, d_weight_background, workspace, batch_size, camera_num, num_tile, gauss_num, total_gauss_all_tiles, tile_size, render_channel_num, use_weight_loss, weight_dim, lb_sched_dim, vector_core_num, cal_pixel, render_channel_num_plus_one, accuracy_backward, weight_background, use_alpha_grad);
    }

}
