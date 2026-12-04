#pragma once
#include "tensorutils.h"
#include "process_cube_vf.h"

__aicore__ inline void cube_based_splatting_cube_cube(GM_ADDR means2d_, GM_ADDR opacity_, GM_ADDR vi_, GM_ADDR conics_, GM_ADDR colors_, GM_ADDR depths_, GM_ADDR sort_gather_tilekey_depth_, GM_ADDR unsort_gather_gauss_idx_, GM_ADDR sort_indices_, GM_ADDR lb_sched_, GM_ADDR tile_grid_, GM_ADDR bg_color_, GM_ADDR sort_gather_gauss_idx_, GM_ADDR tile_gs_num_, GM_ADDR tile_gs_start_pos_, GM_ADDR unnorm_render_result_, GM_ADDR render_result_, GM_ADDR render_weight_, GM_ADDR gs_duplicated_features_, GM_ADDR gs_duplicated_rgbd_, GM_ADDR workspace, int batch_size, int camera_num, int num_tile, int gauss_num, int tile_size, int color_dims, int total_gauss_all_tiles, int opacity_dim, int conics_dim, int lb_sched_dim, int vector_core_num, int cal_pixel, float weight_background) {
    TPipe pipe;
    TPipe* pipe_ptr = GetTPipePtr();
    int _offset = 0;
    SEvent<PIPE_M, PIPE_MTE1, true> _tmp_sevent_valid_l0_0;
    SEvent<PIPE_MTE1, PIPE_M, false> _tmp_sevent_ready_l0_0;
    SEvent<PIPE_FIX, PIPE_M, true> _tmp_sevent_valid_fix_0;
    SEvent<PIPE_M, PIPE_FIX, false> _tmp_sevent_ready_fix_0;
    GlobalTensor<int> lb_sched; lb_sched.SetGlobalBuffer((__gm__ int*) lb_sched_);
    GlobalTensor<int> tile_gs_num; tile_gs_num.SetGlobalBuffer((__gm__ int*) tile_gs_num_);
    GlobalTensor<float> unnorm_render_result; unnorm_render_result.SetGlobalBuffer((__gm__ float*) unnorm_render_result_);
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
    LocalTensor<bfloat16_t> pixel_feature_l0B = AllocateLocalTensor<TPosition::B2, bfloat16_t>(cal_pixel * Align16B(6));
    LocalTensor<bfloat16_t> gs_feature_l0A = AllocateLocalTensor<TPosition::A2, bfloat16_t>(96 * Align16B(6));
    LocalTensor<bfloat16_t> alpha_l0A = AllocateLocalTensor<TPosition::B2, bfloat16_t>(cal_pixel * 96);
    LocalTensor<bfloat16_t> gs_color_l0B = AllocateLocalTensor<TPosition::A2, bfloat16_t>(Align16B(5) * 96);
    LocalTensor<float> alpha_l0c = AllocateLocalTensor<TPosition::CO1, float>(96 * cal_pixel);
    DBuff<float, TPosition::CO1> render_l0c; render_l0c.Init(Align16B(5) * cal_pixel);
    LocalTensor<bfloat16_t> pixel_feature = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(6 * cal_pixel);
    DBuff<float, TPosition::VECCALC> gs_attr_ub; gs_attr_ub.Init(6 * 1152);
    DBuff<float, TPosition::VECCALC> gs_rgbd_ub; gs_rgbd_ub.Init(8 * 1152);
    DBuff<bfloat16_t, TPosition::VECCALC> gs_feature_local; gs_feature_local.Init(6 * 1152);
    DBuff<bfloat16_t, TPosition::VECCALC> gs_rgbd_local; gs_rgbd_local.Init(9 * 1152);
    pipe_ptr->Reset();
    OccupyMMTE1Events();
    InitConstValue(pixel_feature_l1, {1, (uint16_t)((cal_pixel*Align16B(6)) / (16)), 0, 0.0f});
    InitConstValue(gs_feature_l1_vec1.get(0), {1, (uint16_t)((1152*Align16B(6)) / (16)), 0, 0.0f});
    InitConstValue(gs_color_l1_vec1.get(0), {1, (uint16_t)((1152*Align16B(5)) / (16)), 0, 0.0f});
    InitConstValue(gs_feature_l1_vec2.get(0), {1, (uint16_t)((1152*Align16B(6)) / (16)), 0, 0.0f});
    InitConstValue(gs_color_l1_vec2.get(0), {1, (uint16_t)((1152*Align16B(5)) / (16)), 0, 0.0f});
    InitConstValue(gs_feature_l1_vec1.get(1), {1, (uint16_t)((1152*Align16B(6)) / (16)), 0, 0.0f});
    InitConstValue(gs_color_l1_vec1.get(1), {1, (uint16_t)((1152*Align16B(5)) / (16)), 0, 0.0f});
    InitConstValue(gs_feature_l1_vec2.get(1), {1, (uint16_t)((1152*Align16B(6)) / (16)), 0, 0.0f});
    InitConstValue(gs_color_l1_vec2.get(1), {1, (uint16_t)((1152*Align16B(5)) / (16)), 0, 0.0f});
    PipeBarrier<PIPE_ALL>();
    CUBE_READY(1, PIPE_MTE2);
    CUBE_READY(1, PIPE_MTE2);
    int cnt = 0;
    int tile_num_1 = 0;
    int tile_num_2 = 0;
    int start_tile_idx_1 = 0;
    int start_tile_idx_2 = 0;
    int tile_id_1 = 0;
    int tile_id_2 = 0;
    int gs_num_1 = 0;
    int gs_num_2 = 0;
    int valid_gs_num_1 = 0;
    int valid_gs_num_2 = 0;
    int valid_gs_num_1_ceil = 0;
    int valid_gs_num_2_ceil = 0;
    int atomicFlag1 = 0;
    int atomicFlag2 = 0;
    int remain_gs = 0;
    int pixel_feature_init_cube = 0;
    for (int batch_idx = 0; batch_idx < batch_size; batch_idx += 1) {
        for (int camera_idx = 0; camera_idx < camera_num; camera_idx += 1) {
            int cur_tile_idx_1 = 0;
            int cur_tile_idx_2 = 0;
            int tileIDVec1Prev = -1;
            int tileIDVec2Prev = -1;
            start_tile_idx_1 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (vector_core_num + 2*get_block_idx())].GetValue(0);
            tile_num_1 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + 2*get_block_idx()].GetValue(0);
            start_tile_idx_2 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (vector_core_num + 2*get_block_idx() + 1)].GetValue(0);
            tile_num_2 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (2*get_block_idx() + 1)].GetValue(0);
            if (tile_num_1 > 0) {
                tile_id_1 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx_1 + start_tile_idx_1 + 2*vector_core_num)].GetValue(0);
            }
            if (tile_num_2 > 0) {
                tile_id_2 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx_2 + start_tile_idx_2 + 2*vector_core_num)].GetValue(0);
            }
            PipeBarrier<PIPE_ALL>();
            WAIT_VEC(0, PIPE_S);
            for (int _break_flag = 0; _break_flag < 9999; _break_flag += 1) {
                if ((tile_num_1 > 0) && (gs_num_1 == 0)) {
                    gs_num_1 = (int) tile_gs_num[batch_idx * camera_num * num_tile + camera_idx * num_tile + tile_id_1].GetValue(0);
                }
                valid_gs_num_1 = (int) Min(gs_num_1, 1152);
                valid_gs_num_1_ceil = (int) Align16B(valid_gs_num_1);
                gs_num_1 = (int) gs_num_1 - valid_gs_num_1;
                if ((tile_num_2 > 0) && (gs_num_2 == 0)) {
                    gs_num_2 = (int) tile_gs_num[batch_idx * camera_num * num_tile + camera_idx * num_tile + tile_id_2].GetValue(0);
                }
                valid_gs_num_2 = (int) Min(gs_num_2, 1152);
                valid_gs_num_2_ceil = (int) Align16B(valid_gs_num_2);
                gs_num_2 = (int) gs_num_2 - valid_gs_num_2;
                if (tileIDVec1Prev != tile_id_1) {
                    tileIDVec1Prev = (int) tile_id_1;
                    atomicFlag1 = (int) 0;
                } else {
                    atomicFlag1 = (int) 1;
                }
                if (tileIDVec2Prev != tile_id_2) {
                    tileIDVec2Prev = (int) tile_id_2;
                    atomicFlag2 = (int) 0;
                } else {
                    atomicFlag2 = (int) 1;
                }
                WAIT_VEC(0, PIPE_S);
                if ((tile_num_1 > 0) && (valid_gs_num_1_ceil > 0)) {
                    if (pixel_feature_init_cube == 0) {
                        pixel_feature_init_cube = (int) 1;
                        L0NZ2ZN(pixel_feature_l0B, pixel_feature_l1, Align16B(6), cal_pixel, Align16B(6), cal_pixel);
                    }
                    remain_gs = (int) 96;
                    for (int m = 0; m < valid_gs_num_1; m += 96) {
                        if ((-m + valid_gs_num_1) < 96) {
                            remain_gs = (int) -m + valid_gs_num_1;
                        }
                        _tmp_sevent_valid_l0_0.wait();
                        L0NZ2ZN(gs_feature_l0A, gs_feature_l1_vec1.get(cnt)[0 * 16 + m * Align16B(6)], Align16B(6), 96, Align16B(6), 1152);
                        _tmp_sevent_ready_l0_0.set();
                        _tmp_sevent_ready_l0_0.wait();
                        _tmp_sevent_valid_fix_0.wait();
                        MMAD(alpha_l0c, gs_feature_l0A, pixel_feature_l0B, 96, Align16B(6), cal_pixel, true);
                        _tmp_sevent_ready_fix_0.set();
                        _tmp_sevent_ready_fix_0.wait();
                        L0C2L1(alpha_l1, alpha_l0c, 96, cal_pixel, 96, 96, true);
                        set_flag(PIPE_FIX, PIPE_MTE1, 4);
                        wait_flag(PIPE_FIX, PIPE_MTE1, 4);
                        _tmp_sevent_valid_l0_0.set();
                        _tmp_sevent_valid_l0_0.wait();
                        L0NZ2ZN(alpha_l0A, alpha_l1, 96, cal_pixel, 96, cal_pixel);
                        L0NZ2NZ(gs_color_l0B, gs_color_l1_vec1.get(cnt)[0 * 16 + m * Align16B(5)], Align16B(5), 96, Align16B(5), 1152);
                        _tmp_sevent_ready_l0_0.set();
                        _tmp_sevent_ready_l0_0.wait();
                        _tmp_sevent_valid_fix_0.set();
                        _tmp_sevent_valid_fix_0.wait();
                        if ((m == 0) && (atomicFlag1 == 0)) {
                            MMAD(render_l0c.get(0), gs_color_l0B, alpha_l0A, Align16B(5), remain_gs, cal_pixel, true);
                        } else {
                            MMAD(render_l0c.get(0), gs_color_l0B, alpha_l0A, Align16B(5), remain_gs, cal_pixel, false);
                        }
                        _tmp_sevent_valid_l0_0.set();
                        _tmp_sevent_ready_fix_0.set();
                        _tmp_sevent_ready_fix_0.wait();
                        _tmp_sevent_valid_fix_0.set();
                    }
                    if (gs_num_1 == 0) {
                        L0C2GM_NZ2ND(unnorm_render_result[batch_idx * camera_num * num_tile * tile_size * cal_pixel + camera_idx * num_tile * tile_size * cal_pixel + tile_id_1 * tile_size * cal_pixel], render_l0c.get(0), tile_size, cal_pixel, cal_pixel, Align16B(5), false);
                    }
                }
                if ((tile_num_2 > 0) && (valid_gs_num_2_ceil > 0)) {
                    if (pixel_feature_init_cube == 0) {
                        pixel_feature_init_cube = (int) 1;
                        L0NZ2ZN(pixel_feature_l0B, pixel_feature_l1, Align16B(6), cal_pixel, Align16B(6), cal_pixel);
                    }
                    remain_gs = (int) 96;
                    for (int m_1 = 0; m_1 < valid_gs_num_2; m_1 += 96) {
                        if ((-m_1 + valid_gs_num_2) < 96) {
                            remain_gs = (int) -m_1 + valid_gs_num_2;
                        }
                        _tmp_sevent_valid_l0_0.wait();
                        L0NZ2ZN(gs_feature_l0A, gs_feature_l1_vec2.get(cnt)[0 * 16 + m_1 * Align16B(6)], Align16B(6), 96, Align16B(6), 1152);
                        _tmp_sevent_ready_l0_0.set();
                        _tmp_sevent_ready_l0_0.wait();
                        _tmp_sevent_valid_fix_0.wait();
                        MMAD(alpha_l0c, gs_feature_l0A, pixel_feature_l0B, 96, Align16B(6), cal_pixel, true);
                        _tmp_sevent_ready_fix_0.set();
                        _tmp_sevent_ready_fix_0.wait();
                        L0C2L1(alpha_l1, alpha_l0c, 96, cal_pixel, 96, 96, true);
                        set_flag(PIPE_FIX, PIPE_MTE1, 4);
                        wait_flag(PIPE_FIX, PIPE_MTE1, 4);
                        _tmp_sevent_valid_l0_0.set();
                        _tmp_sevent_valid_l0_0.wait();
                        L0NZ2ZN(alpha_l0A, alpha_l1, 96, cal_pixel, 96, cal_pixel);
                        L0NZ2NZ(gs_color_l0B, gs_color_l1_vec2.get(cnt)[0 * 16 + m_1 * Align16B(5)], Align16B(5), 96, Align16B(5), 1152);
                        _tmp_sevent_ready_l0_0.set();
                        _tmp_sevent_ready_l0_0.wait();
                        _tmp_sevent_valid_fix_0.set();
                        _tmp_sevent_valid_fix_0.wait();
                        if ((m_1 == 0) && (atomicFlag2 == 0)) {
                            MMAD(render_l0c.get(1), gs_color_l0B, alpha_l0A, Align16B(5), remain_gs, cal_pixel, true);
                        } else {
                            MMAD(render_l0c.get(1), gs_color_l0B, alpha_l0A, Align16B(5), remain_gs, cal_pixel, false);
                        }
                        _tmp_sevent_valid_l0_0.set();
                        _tmp_sevent_ready_fix_0.set();
                        _tmp_sevent_ready_fix_0.wait();
                        _tmp_sevent_valid_fix_0.set();
                    }
                    if (gs_num_2 == 0) {
                        L0C2GM_NZ2ND(unnorm_render_result[batch_idx * camera_num * num_tile * tile_size * cal_pixel + camera_idx * num_tile * tile_size * cal_pixel + tile_id_2 * tile_size * cal_pixel], render_l0c.get(1), tile_size, cal_pixel, cal_pixel, Align16B(5), false);
                    }
                }
                CUBE_READY(1, PIPE_FIX);
                if ((gs_num_1 == 0) && (tile_num_1 > 0)) {
                    cur_tile_idx_1 = cur_tile_idx_1 + 1;
                    tile_num_1 = tile_num_1 + -1;
                    if (tile_num_1 > 0) {
                        tile_id_1 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx_1 + start_tile_idx_1 + 2*vector_core_num)].GetValue(0);
                    }
                }
                if ((gs_num_2 == 0) && (tile_num_2 > 0)) {
                    cur_tile_idx_2 = cur_tile_idx_2 + 1;
                    tile_num_2 = tile_num_2 + -1;
                    if (tile_num_2 > 0) {
                        tile_id_2 = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx_2 + start_tile_idx_2 + 2*vector_core_num)].GetValue(0);
                    }
                }
                if ((tile_num_1 <= 0) && (tile_num_2 <= 0)) {
                    break;
                }
                cnt = cnt + 1;
            }
        }
    }

    // Auto generated code. Readability is not guaranteed.
}
