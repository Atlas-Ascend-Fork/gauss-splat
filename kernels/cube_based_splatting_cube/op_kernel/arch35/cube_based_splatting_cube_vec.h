#pragma once
#include "tensorutils.h"
#include "process_cube_vf.h"
#include "build_cbs_sorted_metadata.h"
#include "compute_pixel_feature.h"
#include "apply_background_render_simt.h"

__aicore__ inline void cube_based_splatting_cube_vec(GM_ADDR means2d_, GM_ADDR opacity_, GM_ADDR vi_, GM_ADDR conics_, GM_ADDR colors_, GM_ADDR depths_, GM_ADDR sort_gather_tilekey_depth_, GM_ADDR unsort_gather_gauss_idx_, GM_ADDR sort_indices_, GM_ADDR lb_sched_, GM_ADDR tile_grid_, GM_ADDR bg_color_, GM_ADDR weight_background_, GM_ADDR sort_gather_gauss_idx_, GM_ADDR tile_gs_num_, GM_ADDR tile_gs_start_pos_, GM_ADDR unnorm_render_result_, GM_ADDR render_result_, GM_ADDR render_weight_, GM_ADDR render_alpha_, GM_ADDR gs_duplicated_features_, GM_ADDR gs_duplicated_rgbd_, GM_ADDR workspace, int batch_size, int camera_num, int num_tile, int gauss_num, int tile_size, int color_dims, int total_gauss_all_tiles, int opacity_dim, int conics_dim, int lb_sched_dim, int vector_core_num, int cal_pixel) {
    TPipe pipe;
    TPipe* pipe_ptr = GetTPipePtr();
    int _offset = 0;
    DEvent<PIPE_MTE2, PIPE_V, false> _tmp_devent_ready_ubin_1;
    DEvent<PIPE_V, PIPE_MTE2, true> _tmp_devent_valid_ubin_0;
    DEvent<PIPE_V, PIPE_MTE2, true> _tmp_devent_valid_ubin_1;
    DEvent<PIPE_MTE2, PIPE_V, false> _tmp_devent_ready_ubin_0;
    SEvent<PIPE_V, PIPE_MTE3, false> _tmp_sevent_ready_ubout_0;
    SEvent<PIPE_V, PIPE_MTE3, false> _tmp_sevent_ready_ubout_1;
    SEvent<PIPE_MTE3, PIPE_V, true> _tmp_sevent_valid_ubout_1;
    SEvent<PIPE_MTE3, PIPE_V, true> _tmp_sevent_valid_ubout_0;
    GlobalTensor<float> means2d; means2d.SetGlobalBuffer((__gm__ float*) means2d_);
    GlobalTensor<float> opacity; opacity.SetGlobalBuffer((__gm__ float*) opacity_);
    GlobalTensor<float> vi; vi.SetGlobalBuffer((__gm__ float*) vi_);
    GlobalTensor<float> conics; conics.SetGlobalBuffer((__gm__ float*) conics_);
    GlobalTensor<float> colors; colors.SetGlobalBuffer((__gm__ float*) colors_);
    GlobalTensor<float> depths; depths.SetGlobalBuffer((__gm__ float*) depths_);
    GlobalTensor<int> sort_gather_tilekey_depth; sort_gather_tilekey_depth.SetGlobalBuffer((__gm__ int*) sort_gather_tilekey_depth_);
    GlobalTensor<int> unsort_gather_gauss_idx; unsort_gather_gauss_idx.SetGlobalBuffer((__gm__ int*) unsort_gather_gauss_idx_);
    GlobalTensor<int> sort_indices; sort_indices.SetGlobalBuffer((__gm__ int*) sort_indices_);
    GlobalTensor<int> lb_sched; lb_sched.SetGlobalBuffer((__gm__ int*) lb_sched_);
    GlobalTensor<float> tile_grid; tile_grid.SetGlobalBuffer((__gm__ float*) tile_grid_);
    GlobalTensor<float> bg_color; bg_color.SetGlobalBuffer((__gm__ float*) bg_color_);
    GlobalTensor<float> weight_background; weight_background.SetGlobalBuffer((__gm__ float*) weight_background_);
    GlobalTensor<int> sort_gather_gauss_idx; sort_gather_gauss_idx.SetGlobalBuffer((__gm__ int*) sort_gather_gauss_idx_);
    GlobalTensor<int> tile_gs_num; tile_gs_num.SetGlobalBuffer((__gm__ int*) tile_gs_num_);
    GlobalTensor<int> tile_gs_start_pos; tile_gs_start_pos.SetGlobalBuffer((__gm__ int*) tile_gs_start_pos_);
    GlobalTensor<float> unnorm_render_result; unnorm_render_result.SetGlobalBuffer((__gm__ float*) unnorm_render_result_);
    GlobalTensor<float> render_result; render_result.SetGlobalBuffer((__gm__ float*) render_result_);
    GlobalTensor<float> render_weight; render_weight.SetGlobalBuffer((__gm__ float*) render_weight_);
    GlobalTensor<float> render_alpha; render_alpha.SetGlobalBuffer((__gm__ float*) render_alpha_);
    GlobalTensor<float> gs_duplicated_features; gs_duplicated_features.SetGlobalBuffer((__gm__ float*) gs_duplicated_features_);
    GlobalTensor<float> gs_duplicated_rgbd; gs_duplicated_rgbd.SetGlobalBuffer((__gm__ float*) gs_duplicated_rgbd_);
    // pipe_ptr->Reset();
    // OccupyMMTE1Events();
    // END: Auto inserted buffers/events/GMTensors
    // ----- User's codes start from here -----
    LocalTensor<bfloat16_t> pixel_feature_l1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(Align16B(6) * cal_pixel);
    DBuff<bfloat16_t, TPosition::A1> gs_feature_l1_vec1; gs_feature_l1_vec1.Init(Align16B(6) * 1152);
    DBuff<bfloat16_t, TPosition::A1> gs_color_l1_vec1; gs_color_l1_vec1.Init(Align16B(5) * 1152);
    DBuff<bfloat16_t, TPosition::A1> gs_feature_l1_vec2; gs_feature_l1_vec2.Init(Align16B(6) * 1152);
    DBuff<bfloat16_t, TPosition::A1> gs_color_l1_vec2; gs_color_l1_vec2.Init(Align16B(5) * 1152);
    LocalTensor<bfloat16_t> alpha_l1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(96 * cal_pixel);
    LocalTensor<bfloat16_t> pixel_feature = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(6 * cal_pixel);
    DBuff<float, TPosition::VECCALC> gs_attr_ub; gs_attr_ub.Init(6 * 1152);
    DBuff<float, TPosition::VECCALC> gs_rgbd_ub; gs_rgbd_ub.Init(8 * 1152);
    DBuff<bfloat16_t, TPosition::VECCALC> gs_feature_local; gs_feature_local.Init(6 * 1152);
    DBuff<bfloat16_t, TPosition::VECCALC> gs_rgbd_local; gs_rgbd_local.Init(9 * 1152);
    pipe_ptr->Reset();
    OccupyMMTE1Events();
    Simt::VF_CALL<compute_pixel_feature>(Simt::Dim3{256, 1, 1}, (__ubuf__ bfloat16_t*) (pixel_feature).GetPhyAddr(), tile_size);
    int cnt = 0;
    int tile_id = 0;
    int gs_sta_pos = 0;
    int valid_gs_num = 0;
    int valid_gs_num_ceil = 0;
    int gs_num = 0;
    int tile_num = 0;
    int tile_num_another_core = 0;
    int valid_gs_num_another_core = 0;
    int gs_num_another_core = 0;
    int start_tile_idx = 0;
    int start_tile_another_idx = 0;
    int tile_id_another_core = 0;
    int pixel_feature_init_vec = 0;
    int bc_offset = 0;
    int base_offset = 0;
    for (int batch_idx = 0; batch_idx < batch_size; batch_idx += 1) {
        for (int camera_idx = 0; camera_idx < camera_num; camera_idx += 1) {
            int cur_tile_idx = 0;
            int cur_tile_idx_another_core = 0;
            base_offset = (int) gauss_num*(batch_idx*camera_num + camera_idx);
            bc_offset = (int) total_gauss_all_tiles*(batch_idx*camera_num + camera_idx);
            _tmp_sevent_valid_ubout_0.wait();
            Simt::VF_CALL<build_cbs_sorted_metadata>(Simt::Dim3{512, 1, 1}, (__gm__ float*) (gs_duplicated_features).GetPhyAddr(), (__gm__ float*) (gs_duplicated_rgbd).GetPhyAddr(), (__gm__ int*) (sort_gather_tilekey_depth).GetPhyAddr(), (__gm__ int*) (unsort_gather_gauss_idx).GetPhyAddr(), (__gm__ int*) (sort_indices).GetPhyAddr(), (__gm__ float*) (means2d).GetPhyAddr(), (__gm__ float*) (opacity).GetPhyAddr(), (__gm__ float*) (vi).GetPhyAddr(), (__gm__ float*) (conics).GetPhyAddr(), (__gm__ float*) (colors).GetPhyAddr(), (__gm__ float*) (depths).GetPhyAddr(), (__gm__ float*) (tile_grid).GetPhyAddr(), (__gm__ int*) (sort_gather_gauss_idx).GetPhyAddr(), (__gm__ int*) (tile_gs_num).GetPhyAddr(), (__gm__ int*) (tile_gs_start_pos).GetPhyAddr(), batch_idx * camera_num + camera_idx, bc_offset, GetBlockIdx(), vector_core_num, num_tile, base_offset, gauss_num, color_dims, total_gauss_all_tiles, tile_size);
            start_tile_idx = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (vector_core_num + GetBlockIdx())].GetValue(0);
            tile_num = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + GetBlockIdx()].GetValue(0);
            if (tile_num > 0) {
                tile_id = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx + start_tile_idx + 2*vector_core_num)].GetValue(0);
            }
            if (get_subblockid() == 0) {
                start_tile_another_idx = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (vector_core_num + GetBlockIdx() + 1)].GetValue(0);
                tile_num_another_core = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (GetBlockIdx() + 1)].GetValue(0);
                if (tile_num_another_core > 0) {
                    tile_id_another_core = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx_another_core + start_tile_another_idx + 2*vector_core_num)].GetValue(0);
                }
            } else {
                start_tile_another_idx = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (vector_core_num + GetBlockIdx() - 1)].GetValue(0);
                tile_num_another_core = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (GetBlockIdx() - 1)].GetValue(0);
                if (tile_num_another_core > 0) {
                    tile_id_another_core = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx_another_core + start_tile_another_idx + 2*vector_core_num)].GetValue(0);
                }
            }
            ALLVEC_READY(2, PIPE_V);
            ALLVEC_WAIT(2, PIPE_V);
            PipeBarrier<PIPE_ALL>();
            VEC_READY(0, PIPE_MTE3);
            _tmp_sevent_ready_ubout_0.set();
            _tmp_sevent_ready_ubout_0.wait();
            for (int _break_flag = 0; _break_flag < 9999; _break_flag += 1) {
                if ((tile_num > 0) && (gs_num == 0)) {
                    gs_num = (int) tile_gs_num[batch_idx * camera_num * num_tile + camera_idx * num_tile + tile_id].GetValue(0);
                    if (tile_id == 0) {
                        gs_sta_pos = (int) 0;
                    } else {
                        gs_sta_pos = (int) tile_gs_start_pos[batch_idx * camera_num * num_tile + camera_idx * num_tile + (tile_id - 1)].GetValue(0);
                    }
                }
                valid_gs_num = (int) Min(gs_num, 1152);
                valid_gs_num_ceil = (int) Align16B(valid_gs_num);
                gs_num = (int) gs_num - valid_gs_num;
                if ((tile_num_another_core > 0) && (gs_num_another_core == 0)) {
                    gs_num_another_core = (int) tile_gs_num[batch_idx * camera_num * num_tile + camera_idx * num_tile + tile_id_another_core].GetValue(0);
                }
                valid_gs_num_another_core = (int) Min(gs_num_another_core, 1152);
                gs_num_another_core = (int) gs_num_another_core - valid_gs_num_another_core;
                WAIT_CUBE(1, PIPE_S);
                // cube 会在 prologue 清零该 L1 区，必须在其后上载；且不能依赖"首个 tile 非空"，
                // 否则开头为空的 block 会锁存全零 pixel_feature（16x16 纯背景）。
                if (pixel_feature_init_vec == 0 && get_subblockid() == 0) {
                    pixel_feature_init_vec = (int) 1;
                    // UB->L1 走 MTE3：用 V->MTE3 事件保证 compute_pixel_feature 的 UB 写入可见。
                    _tmp_sevent_ready_ubout_0.set();
                    _tmp_sevent_ready_ubout_0.wait();
                    UB2L1_ND2NZ(pixel_feature_l1, pixel_feature, Align16B(6), cal_pixel, 6, cal_pixel, cal_pixel);
                }
                if ((tile_num > 0) && (valid_gs_num_ceil > 0)) {
                    _tmp_devent_valid_ubin_1.wait();
                    GM2UBPAD(gs_attr_ub.get(cnt), gs_duplicated_features[batch_idx * camera_num * 6 * total_gauss_all_tiles + camera_idx * 6 * total_gauss_all_tiles + gs_sta_pos], 6, 4*valid_gs_num_ceil, 4*total_gauss_all_tiles - 4*valid_gs_num_ceil, ((1152 - valid_gs_num_ceil) / (8)));
                    GM2UBPAD(gs_rgbd_ub.get(cnt), gs_duplicated_rgbd[batch_idx * camera_num * (color_dims + 2) * total_gauss_all_tiles + camera_idx * (color_dims + 2) * total_gauss_all_tiles + gs_sta_pos], color_dims + 1, 4*valid_gs_num_ceil, 4*total_gauss_all_tiles - 4*valid_gs_num_ceil, ((1152 - valid_gs_num_ceil) / (8)));
                    _tmp_devent_ready_ubin_1.set();
                    _tmp_devent_ready_ubin_1.wait();
                    _tmp_sevent_valid_ubout_1.wait();
                    process_cube_vf((__ubuf__ float*) (gs_attr_ub.get(cnt)).GetPhyAddr(), (__ubuf__ float*) (gs_rgbd_ub.get(cnt)).GetPhyAddr(), (__ubuf__ bfloat16_t*) (gs_feature_local.get(cnt)).GetPhyAddr(), (__ubuf__ bfloat16_t*) (gs_rgbd_local.get(cnt)).GetPhyAddr(), valid_gs_num, color_dims + 1);
                    _tmp_sevent_ready_ubout_1.set();
                    _tmp_sevent_ready_ubout_1.wait();
                    if (get_subblockid() == 0) {
                        UB2L1_ND2NZ(gs_feature_l1_vec1.get(cnt), gs_feature_local.get(cnt), Align16B(6), 1152, 6, valid_gs_num_ceil, 1152);
                        UB2L1_ND2NZ(gs_color_l1_vec1.get(cnt), gs_rgbd_local.get(cnt), Align16B(5), 1152, color_dims + 2, valid_gs_num_ceil, 1152);
                    } else {
                        UB2L1_ND2NZ(gs_feature_l1_vec2.get(cnt), gs_feature_local.get(cnt), Align16B(6), 1152, 6, valid_gs_num_ceil, 1152);
                        UB2L1_ND2NZ(gs_color_l1_vec2.get(cnt), gs_rgbd_local.get(cnt), Align16B(5), 1152, color_dims + 2, valid_gs_num_ceil, 1152);
                    }
                    _tmp_devent_valid_ubin_1.set();
                    _tmp_sevent_valid_ubout_1.set();
                }
                VEC_READY(0, PIPE_MTE3);
                if (tile_num > 0 && gs_num == 0) {
                    cur_tile_idx = cur_tile_idx + 1;
                    --tile_num;
                    if (tile_num > 0) {
                        tile_id = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx + start_tile_idx + 2*vector_core_num)].GetValue(0);
                    }

                } else {
                    gs_sta_pos = gs_sta_pos + valid_gs_num;
                }
                if (tile_num_another_core > 0 && gs_num_another_core == 0) {
                    cur_tile_idx_another_core = cur_tile_idx_another_core + 1;
                    --tile_num_another_core;
                    if (tile_num_another_core > 0) {
                        tile_id_another_core = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx_another_core + start_tile_another_idx + 2*vector_core_num)].GetValue(0);
                    }

                }
                if ((tile_num <= 0) && (tile_num_another_core <= 0)) {
                    break;
                }
                cnt = cnt + 1;
            }
            _tmp_sevent_valid_ubout_0.set();
        }
    }
    WAIT_CUBE(1, PIPE_S);
    WAIT_CUBE(1, PIPE_S);
    ALLVEC_READY(2, PIPE_V);
    ALLVEC_WAIT(2, PIPE_V);
    Simt::VF_CALL<apply_background_render_simt>(Simt::Dim3{1024, 1, 1}, (__gm__ float*) (unnorm_render_result).GetPhyAddr(), (__gm__ float*) (render_result).GetPhyAddr(), (__gm__ float*) (render_weight).GetPhyAddr(), (__gm__ float*) (render_alpha).GetPhyAddr(), (__gm__ int*) (tile_gs_num).GetPhyAddr(), (__gm__ float*) (bg_color).GetPhyAddr(), (__gm__ float*) (weight_background).GetPhyAddr(), GetBlockIdx(), 2*GetBlockNum(), batch_size, camera_num, num_tile, cal_pixel, color_dims);

    // Auto generated code. Readability is not guaranteed.
}
