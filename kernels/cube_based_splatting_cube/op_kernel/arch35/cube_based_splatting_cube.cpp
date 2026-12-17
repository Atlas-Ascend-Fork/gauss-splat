#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "tensorutils.h"
#include "cube_based_splatting_cube_cube.h"
#include "cube_based_splatting_cube_vec.h"


extern "C" __global__ __aicore__ void cube_based_splatting_cube(GM_ADDR means2d, GM_ADDR opacity, GM_ADDR vi, GM_ADDR conics, GM_ADDR colors, GM_ADDR depths, GM_ADDR sort_gather_tilekey_depth, GM_ADDR unsort_gather_gauss_idx, GM_ADDR sort_indices, GM_ADDR lb_sched, GM_ADDR tile_grid, GM_ADDR bg_color, GM_ADDR sort_gather_gauss_idx, GM_ADDR tile_gs_num, GM_ADDR tile_gs_start_pos, GM_ADDR unnorm_render_result, GM_ADDR render_result, GM_ADDR render_weight, GM_ADDR render_alpha, GM_ADDR gs_duplicated_features, GM_ADDR gs_duplicated_rgbd, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA(tiling_data, tiling);
    PipeBarrier<PIPE_ALL>();
    int batch_size = tiling_data.batch_size;
    int camera_num = tiling_data.camera_num;
    int num_tile = tiling_data.num_tile;
    int gauss_num = tiling_data.gauss_num;
    int tile_size = tiling_data.tile_size;
    int color_dims = tiling_data.color_dims;
    int total_gauss_all_tiles = tiling_data.total_gauss_all_tiles;
    int opacity_dim = tiling_data.opacity_dim;
    int conics_dim = tiling_data.conics_dim;
    int lb_sched_dim = tiling_data.lb_sched_dim;
    int vector_core_num = tiling_data.vector_core_num;
    int cal_pixel = tiling_data.cal_pixel;
    float weight_background = tiling_data.weight_background;
    if ASCEND_IS_AIC{
        cube_based_splatting_cube_cube(means2d, opacity, vi, conics, colors, depths, sort_gather_tilekey_depth, unsort_gather_gauss_idx, sort_indices, lb_sched, tile_grid, bg_color, sort_gather_gauss_idx, tile_gs_num, tile_gs_start_pos, unnorm_render_result, render_result, render_weight, render_alpha, gs_duplicated_features, gs_duplicated_rgbd, workspace, batch_size, camera_num, num_tile, gauss_num, tile_size, color_dims, total_gauss_all_tiles, opacity_dim, conics_dim, lb_sched_dim, vector_core_num, cal_pixel, weight_background);
    }
    if ASCEND_IS_AIV{
        cube_based_splatting_cube_vec(means2d, opacity, vi, conics, colors, depths, sort_gather_tilekey_depth, unsort_gather_gauss_idx, sort_indices, lb_sched, tile_grid, bg_color, sort_gather_gauss_idx, tile_gs_num, tile_gs_start_pos, unnorm_render_result, render_result, render_weight, render_alpha, gs_duplicated_features, gs_duplicated_rgbd, workspace, batch_size, camera_num, num_tile, gauss_num, tile_size, color_dims, total_gauss_all_tiles, opacity_dim, conics_dim, lb_sched_dim, vector_core_num, cal_pixel, weight_background);
    }

}
