#pragma once
#include "tensorutils.h"
#include "stage1_compute_gs_color_vf.h"
#include "stage1_compute_gs_feature_vf.h"
#include "stage2_compute_d_color_vf.h"
#include "stage4_compute_d_alpha0_vf.h"
#include "stage4_compute_grad_abs_vf.h"
#include "stage6_compute_final_gradients_acc_vf.h"
#include "stage6_compute_final_gradients_vf.h"

__aicore__ inline void cube_based_splatting_bwd_cube(GM_ADDR d_color_norm_, GM_ADDR render_color_, GM_ADDR gs_duplicated_features_, GM_ADDR gs_duplicated_rgbd_, GM_ADDR tile_gs_num_, GM_ADDR tile_gs_start_pos_, GM_ADDR sort_gather_gauss_idx_, GM_ADDR lb_sched_, GM_ADDR v_weight_, GM_ADDR bg_color_, GM_ADDR weight_background_, GM_ADDR opacity_, GM_ADDR vi_, GM_ADDR v_alpha_, GM_ADDR d_gs_, GM_ADDR d_opacity_, GM_ADDR d_vi_, GM_ADDR alpha_max_out_, GM_ADDR grab_abs_out_, GM_ADDR d_weight_background_, GM_ADDR workspace, int batch_size, int camera_num, int num_tile, int gauss_num, int total_gauss_all_tiles, int tile_size, int render_channel_num, int use_weight_loss, int weight_dim, int lb_sched_dim, int vector_core_num, int cal_pixel, int render_channel_num_plus_one, int accuracy_backward, int use_alpha_grad) {
    TPipe pipe;
    TPipe* pipe_ptr = GetTPipePtr();
    int _offset = 0;
    SEvent<PIPE_M, PIPE_MTE1, true> _tmp_sevent_valid_l0_0;
    SEvent<PIPE_MTE1, PIPE_M, false> _tmp_sevent_ready_l0_0;
    DEvent<PIPE_M, PIPE_MTE1, true> _tmp_devent_valid_l0_1;
    DEvent<PIPE_MTE1, PIPE_M, false> _tmp_devent_ready_l0_1;
    DEvent<PIPE_M, PIPE_MTE1, true> _tmp_devent_valid_l0_2;
    DEvent<PIPE_MTE1, PIPE_M, false> _tmp_devent_ready_l0_2;
    SEvent<PIPE_FIX, PIPE_M, true> _tmp_sevent_valid_fix_0;
    SEvent<PIPE_M, PIPE_FIX, false> _tmp_sevent_ready_fix_0;
    DEvent<PIPE_FIX, PIPE_M, true> _tmp_devent_valid_fix_1;
    DEvent<PIPE_M, PIPE_FIX, false> _tmp_devent_ready_fix_1;
    DEvent<PIPE_MTE1, PIPE_FIX, true> _tmp_devent_valid_auto_fix_mte1_0;
    DEvent<PIPE_FIX, PIPE_MTE1, false> _tmp_devent_ready_auto_fix_mte1_0;
    GlobalTensor<int> tile_gs_num; tile_gs_num.SetGlobalBuffer((__gm__ int*) tile_gs_num_);
    GlobalTensor<int> lb_sched; lb_sched.SetGlobalBuffer((__gm__ int*) lb_sched_);
    // pipe_ptr->Reset();
    // OccupyMMTE1Events();
    // END: Auto inserted buffers/events/GMTensors
    // ----- User's codes start from here -----
    LocalTensor<bfloat16_t> pixel_feature_l1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(Align16B(6) * cal_pixel);
    LocalTensor<bfloat16_t> gs_feature_l1_vec1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(Align16B(6) * 1728);
    LocalTensor<bfloat16_t> gs_color_l1_vec1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(16 * 1728);
    LocalTensor<bfloat16_t> d_color_l1_vec1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(16 * cal_pixel);
    DBuff<bfloat16_t, TPosition::A1> alpha_l1; alpha_l1.Init(48 * cal_pixel);
    LocalTensor<bfloat16_t> d_alpha0_l1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(384 * cal_pixel);
    LocalTensor<bfloat16_t> pixel_feature_l0B = AllocateLocalTensor<TPosition::B2, bfloat16_t>(cal_pixel * Align16B(6));
    LocalTensor<bfloat16_t> d_color_l0B = AllocateLocalTensor<TPosition::B2, bfloat16_t>(16 * cal_pixel);
    LocalTensor<bfloat16_t> d_color_l0B_t = AllocateLocalTensor<TPosition::B2, bfloat16_t>(cal_pixel * 16);
    DBuff<bfloat16_t, TPosition::A2> alpha_l0A; alpha_l0A.Init(48 * cal_pixel);
    DBuff<bfloat16_t, TPosition::A2> gs_feature_l0A; gs_feature_l0A.Init(48 * Align16B(6));
    DBuff<bfloat16_t, TPosition::A2> gs_color_l0A; gs_color_l0A.Init(48 * 16);
    LocalTensor<bfloat16_t> pixel_feature_l0A = AllocateLocalTensor<TPosition::A2, bfloat16_t>(Align16B(6) * cal_pixel);
    DBuff<float, TPosition::CO1> alpha1_l0c; alpha1_l0c.Init(48 * cal_pixel);
    DBuff<float, TPosition::CO1> dalpha1_l0c; dalpha1_l0c.Init(48 * cal_pixel);
    LocalTensor<float> d_gs_color_l0c = AllocateLocalTensor<TPosition::CO1, float>(384 * 16);
    DBuff<float, TPosition::VECCALC> gs_attr_ub; gs_attr_ub.Init(6 * 1728);
    LocalTensor<float> weight_ub = AllocateLocalTensor<TPosition::VECCALC, float>(1 * cal_pixel);
    LocalTensor<bfloat16_t> pixel_feature = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(6 * cal_pixel);
    LocalTensor<float> v_weight_ub = AllocateLocalTensor<TPosition::VECCALC, float>(1 * cal_pixel);
    LocalTensor<bfloat16_t> gs_feature_local = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(6 * 1728);
    pipe_ptr->Reset();
    OccupyMMTE1Events();
    DBuff<float, TPosition::VECCALC> gs_attr_ub_placehold1; gs_attr_ub_placehold1.Init(6 * 1728);
    LocalTensor<float> weight_ub_placehold1 = AllocateLocalTensor<TPosition::VECCALC, float>(1 * cal_pixel);
    LocalTensor<bfloat16_t> pixel_feature_placehold1 = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(6 * cal_pixel);
    LocalTensor<float> v_weight_ub_placehold1 = AllocateLocalTensor<TPosition::VECCALC, float>(1 * cal_pixel);
    LocalTensor<bfloat16_t> d_color_local = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(9 * cal_pixel);
    LocalTensor<bfloat16_t> gs_color_local = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(9 * 1728);
    LocalTensor<float> gs_rgbd = AllocateLocalTensor<TPosition::VECCALC, float>(9 * 1728);
    LocalTensor<float> render_color_ub = AllocateLocalTensor<TPosition::VECCALC, float>(9 * cal_pixel);
    LocalTensor<float> d_color_norm_ub = AllocateLocalTensor<TPosition::VECCALC, float>(8 * cal_pixel);
    LocalTensor<float> d_gs_output = AllocateLocalTensor<TPosition::VECCALC, float>(6 * 192);
    LocalTensor<float> d_gs_feature_ub = AllocateLocalTensor<TPosition::VECCALC, float>(16 * 192);
    pipe_ptr->Reset();
    OccupyMMTE1Events();
    DBuff<float, TPosition::VECCALC> gs_attr_ub_placehold; gs_attr_ub_placehold.Init(6 * 1728);
    LocalTensor<float> weight_ub_placehold = AllocateLocalTensor<TPosition::VECCALC, float>(1 * cal_pixel);
    LocalTensor<bfloat16_t> pixel_feature_placehold = AllocateLocalTensor<TPosition::VECCALC, bfloat16_t>(3 * cal_pixel);
    DBuff<bfloat16_t, TPosition::VECCALC> dalpha0_ub; dalpha0_ub.Init(24 * cal_pixel);
    DBuff<bfloat16_t, TPosition::VECCALC> dalpha_ub; dalpha_ub.Init(24 * cal_pixel);
    DBuff<bfloat16_t, TPosition::VECCALC> alpha_ub; alpha_ub.Init(24 * cal_pixel);
    LocalTensor<half> alpha_max_local_ub = AllocateLocalTensor<TPosition::VECCALC, half>(1 * 192);
    LocalTensor<float> grad_abs_local_ub = AllocateLocalTensor<TPosition::VECCALC, float>(1 * 384);
    LocalTensor<float> d_gs_color_ub = AllocateLocalTensor<TPosition::VECCALC, float>(192 * 16);
    DBuff<bfloat16_t, TPosition::B2> d_alpha0_l0B; d_alpha0_l0B.Init(32 * cal_pixel);
    LocalTensor<float> d_gs_feature_l0c = AllocateLocalTensor<TPosition::CO1, float>(Align16B(6) * 384);
    InitConstValue(pixel_feature_l1, {1, (uint16_t)(((cal_pixel*Align16B(6)) / (16))), 0, 0.0f});
    InitConstValue(gs_feature_l1_vec1, {1, (uint16_t)(((1728*Align16B(6)) / (16))), 0, 0.0f});
    InitConstValue(d_color_l1_vec1, {1, (uint16_t)(((16*cal_pixel) / (16))), 0, 0.0f});
    InitConstValue(gs_color_l1_vec1, {1, (uint16_t)(1728), 0, 0.0f});
    CUBE_READY(0, PIPE_FIX);
    CUBE_READY(0, PIPE_FIX);
    int tile_num = 0;
    int start_tile_idx = 0;
    int tile_id = 0;
    int gs_num = 0;
    int tile_total_gs_num = 0;
    int gs_chunk_offset = 0;
    int valid_gs_num = 0;
    int m = 0;
    int pixel_feature_init_cube = 0;
    int outter_loop_time = 0;
    int loop_gs_num = 0;
    int pingpong_idx = 0;
    int pingpong_idx_stage2 = 0;
    int loop_time = 0;
    for (int batch_idx = 0; batch_idx < batch_size; batch_idx += 1) {
        for (int camera_idx = 0; camera_idx < camera_num; camera_idx += 1) {
            tile_num = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + get_block_idx()].GetValue(0);
            start_tile_idx = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (((vector_core_num) / (2)) + get_block_idx())].GetValue(0);
            int cur_tile_idx = 0;
            for (int _break_flag = 0; _break_flag < 9999; _break_flag += 1) {
                if (tile_num > 0) {
                    tile_id = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx + start_tile_idx + 2*((vector_core_num) / (2)))].GetValue(0);
                    tile_total_gs_num = (int) tile_gs_num[batch_idx * camera_num * num_tile + camera_idx * num_tile + tile_id].GetValue(0);
                    gs_num = (int) -gs_chunk_offset + tile_total_gs_num;
                    valid_gs_num = (int) Min(gs_num, 1728);
                    gs_num = (int) gs_num - valid_gs_num;
                }
                WAIT_VEC(1, PIPE_S);
                if (tile_num > 0) {
                    if (pixel_feature_init_cube == 0) {
                        pixel_feature_init_cube = (int) 1;
                        L0NZ2NZ(pixel_feature_l0A, pixel_feature_l1, Align16B(6), cal_pixel, Align16B(6), cal_pixel);
                    }
                    outter_loop_time = (int) CeilDiv(valid_gs_num, 384);
                    loop_gs_num = (int) 384;
                    for (int outter_idx = 0; outter_idx < outter_loop_time; outter_idx += 1) {
                        if (outter_idx == (outter_loop_time - 1)) {
                            loop_gs_num = (int) -384*outter_idx + valid_gs_num;
                        }
                        _tmp_sevent_valid_l0_0.wait();
                        L0NZ2NZ(d_color_l0B, d_color_l1_vec1, 16, cal_pixel, 16, cal_pixel);
                        L0NZ2ZN(d_color_l0B_t, d_color_l1_vec1, 16, cal_pixel, 16, cal_pixel);
                        L0NZ2ZN(pixel_feature_l0B, pixel_feature_l1, Align16B(6), cal_pixel, Align16B(6), cal_pixel);
                        loop_time = (int) CeilDiv(loop_gs_num, 48);
                        _tmp_sevent_ready_l0_0.set();
                        _tmp_sevent_ready_l0_0.wait();
                        _tmp_sevent_valid_fix_0.wait();
                        for (int idx = 0; idx < loop_time; idx += 1) {
                            WAIT_VEC(5, PIPE_S);
                            m = (int) 48*idx;
                            _tmp_devent_valid_l0_1.wait();
                            L0NZ2ZN(gs_feature_l0A.get(pingpong_idx), gs_feature_l1_vec1[0 * 16 + (m + 384*outter_idx) * Align16B(6)], Align16B(6), 48, Align16B(6), 1728);
                            _tmp_devent_ready_l0_1.set();
                            _tmp_devent_ready_l0_1.wait();
                            _tmp_devent_valid_fix_1.wait();
                            MMAD(alpha1_l0c.get(pingpong_idx), gs_feature_l0A.get(pingpong_idx), pixel_feature_l0B, 48, Align16B(6), cal_pixel, true);
                            LocalTensor<float> _tmp_tensor_475 = alpha1_l0c.get(pingpong_idx);
                            _tmp_devent_ready_fix_1.set();
                            _tmp_devent_ready_fix_1.wait();
                            _tmp_devent_valid_auto_fix_mte1_0.wait();
                            L0C2L1(alpha_l1.get(pingpong_idx), _tmp_tensor_475, 48, cal_pixel, 48, 48, true);
                            LocalTensor<float> _tmp_tensor_477 = alpha1_l0c.get(pingpong_idx);
                            L0C2UB_NZ2ND(alpha_ub.get(pingpong_idx), _tmp_tensor_477[0 * 16 + 0 * 48], 24, cal_pixel, cal_pixel, 48, 0, 0, false);
                            LocalTensor<float> _tmp_tensor_481 = alpha1_l0c.get(pingpong_idx);
                            L0C2UB_NZ2ND(alpha_ub.get(pingpong_idx), _tmp_tensor_481[24 * 16 + 0 * 48], 24, cal_pixel, cal_pixel, 48, 0, 1, false);
                            _tmp_devent_valid_l0_1.set();
                            _tmp_devent_valid_l0_1.wait();
                            L0NZ2ZN(gs_color_l0A.get(pingpong_idx), gs_color_l1_vec1[0 * 16 + (m + 384*outter_idx) * 16], 16, 48, 16, 1728);
                            _tmp_devent_ready_l0_1.set();
                            _tmp_devent_ready_l0_1.wait();
                            _tmp_devent_valid_fix_1.set();
                            _tmp_devent_valid_fix_1.wait();
                            MMAD(dalpha1_l0c.get(pingpong_idx), gs_color_l0A.get(pingpong_idx), d_color_l0B_t, 48, 16, cal_pixel, true);
                            LocalTensor<float> _tmp_tensor_498 = dalpha1_l0c.get(pingpong_idx);
                            _tmp_devent_ready_fix_1.set();
                            _tmp_devent_ready_fix_1.wait();
                            L0C2UB_NZ2ND(dalpha_ub.get(pingpong_idx), _tmp_tensor_498[0 * 16 + 0 * 48], 24, cal_pixel, cal_pixel, 48, 0, 0, false);
                            LocalTensor<float> _tmp_tensor_502 = dalpha1_l0c.get(pingpong_idx);
                            L0C2UB_NZ2ND(dalpha_ub.get(pingpong_idx), _tmp_tensor_502[24 * 16 + 0 * 48], 24, cal_pixel, cal_pixel, 48, 0, 1, false);
                            CUBE_READY(2, PIPE_FIX);
                            _tmp_devent_valid_l0_1.set();
                            _tmp_devent_valid_l0_1.wait();
                            _tmp_devent_ready_auto_fix_mte1_0.set();
                            _tmp_devent_ready_auto_fix_mte1_0.wait();
                            L0NZ2NZ(alpha_l0A.get(pingpong_idx), alpha_l1.get(pingpong_idx), 48, cal_pixel, 48, cal_pixel);
                            _tmp_devent_ready_l0_1.set();
                            _tmp_devent_ready_l0_1.wait();
                            _tmp_devent_valid_fix_1.set();
                            _tmp_devent_valid_fix_1.wait();
                            MMAD(d_gs_color_l0c[m * 16 + 0 * 384], alpha_l0A.get(pingpong_idx), d_color_l0B, 48, cal_pixel, 16, true);
                            pingpong_idx = pingpong_idx + 1;
                            _tmp_devent_valid_l0_1.set();
                            _tmp_devent_ready_fix_1.set();
                            _tmp_devent_ready_fix_1.wait();
                            _tmp_devent_valid_fix_1.set();
                            _tmp_devent_valid_auto_fix_mte1_0.set();
                        }
                        _tmp_sevent_ready_fix_0.set();
                        _tmp_sevent_ready_fix_0.wait();
                        L0C2UB_NZ2ND(d_gs_color_ub, d_gs_color_l0c, 384, 16, 16, 384, 1, 0, false);
                        CUBE_READY(4, PIPE_FIX);
                        WAIT_VEC(3, PIPE_S);
                        loop_time = (int) CeilDiv(loop_gs_num, 32);
                        _tmp_sevent_valid_fix_0.set();
                        _tmp_sevent_valid_fix_0.wait();
                        for (int idx_1 = 0; idx_1 < loop_time; idx_1 += 1) {
                            m = (int) 32*idx_1;
                            _tmp_devent_valid_l0_2.wait();
                            L0NZ2NZ(d_alpha0_l0B.get(pingpong_idx_stage2), d_alpha0_l1[m * 16 + 0 * 384], 32, cal_pixel, 384, cal_pixel);
                            _tmp_devent_ready_l0_2.set();
                            _tmp_devent_ready_l0_2.wait();
                            MMAD(d_gs_feature_l0c[0 * 16 + m * Align16B(6)], pixel_feature_l0A, d_alpha0_l0B.get(pingpong_idx_stage2), Align16B(6), cal_pixel, 32, true);
                            pingpong_idx_stage2 = pingpong_idx_stage2 + 1;
                            _tmp_devent_valid_l0_2.set();
                        }
                        _tmp_sevent_ready_fix_0.set();
                        _tmp_sevent_ready_fix_0.wait();
                        L0C2UB_NZ2ND(d_gs_feature_ub, d_gs_feature_l0c, 16, 384, 192, Align16B(6), 2, 0, false);
                        PipeBarrier<PIPE_ALL>();
                        CUBE_READY(6, PIPE_FIX);
                        _tmp_sevent_valid_l0_0.set();
                        _tmp_sevent_valid_fix_0.set();
                    }
                }
                if (tile_num > 0) {
                    gs_chunk_offset = gs_chunk_offset + valid_gs_num;
                    if (gs_chunk_offset >= tile_total_gs_num) {
                        cur_tile_idx = cur_tile_idx + 1;
                        tile_num = tile_num + -1;
                        gs_chunk_offset = (int) 0;
                    }
                }
                CUBE_READY(0, PIPE_FIX);
                if (tile_num <= 0) {
                    break;
                }
            }
        }
    }
    WAIT_VEC(5, PIPE_S);
    WAIT_VEC(5, PIPE_S);

    // Auto generated code. Readability is not guaranteed.
}
