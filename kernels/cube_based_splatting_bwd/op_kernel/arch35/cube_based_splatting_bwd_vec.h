#pragma once
#include "tensorutils.h"
#include "stage1_compute_gs_color_vf.h"
#include "stage1_compute_gs_feature_vf.h"
#include "stage2_compute_d_color_vf.h"
#include "stage4_compute_d_alpha0_vf.h"
#include "stage4_compute_grad_abs_vf.h"
#include "stage6_compute_final_gradients_acc_vf.h"
#include "stage6_compute_final_gradients_vf.h"
#include "atomic_add_scatter_color_simt.h"
#include "atomic_add_scatter_feature_simt.h"
#include "compute_pixel_feature_simt.h"
#include "split_alpha_grad_simt.h"
#include "accumulate_d_weight_background_simt.h"
#include "zero_d_gs_simt.h"

__aicore__ inline void cube_based_splatting_bwd_vec(GM_ADDR d_color_norm_, GM_ADDR render_color_, GM_ADDR gs_duplicated_features_, GM_ADDR gs_duplicated_rgbd_, GM_ADDR tile_gs_num_, GM_ADDR tile_gs_start_pos_, GM_ADDR sort_gather_gauss_idx_, GM_ADDR lb_sched_, GM_ADDR v_weight_, GM_ADDR bg_color_, GM_ADDR weight_background_, GM_ADDR opacity_, GM_ADDR vi_, GM_ADDR v_alpha_, GM_ADDR d_gs_, GM_ADDR d_opacity_, GM_ADDR d_vi_, GM_ADDR alpha_max_out_, GM_ADDR grad_abs_out_, GM_ADDR d_weight_background_, GM_ADDR workspace, int batch_size, int camera_num, int num_tile, int gauss_num, int total_gauss_all_tiles, int tile_size, int render_channel_num, int use_weight_loss, int weight_dim, int lb_sched_dim, int vector_core_num, int cal_pixel, int render_channel_num_plus_one, int accuracy_backward, int use_alpha_grad) {
    TPipe pipe;
    TPipe* pipe_ptr = GetTPipePtr();
    int _offset = 0;
    DEvent<PIPE_MTE3, PIPE_V, true> _tmp_devent_valid_ubout_2;
    DEvent<PIPE_V, PIPE_MTE3, false> _tmp_devent_ready_ubout_2;
    DEvent<PIPE_MTE3, PIPE_V, true> _tmp_devent_valid_ubout_3;
    DEvent<PIPE_V, PIPE_MTE3, false> _tmp_devent_ready_ubout_3;
    SEvent<PIPE_V, PIPE_MTE2, true> _tmp_sevent_valid_ubin_0;
    SEvent<PIPE_MTE2, PIPE_V, false> _tmp_sevent_ready_ubin_0;
    SEvent<PIPE_V, PIPE_MTE2, true> _tmp_sevent_valid_ubin_1;
    SEvent<PIPE_MTE2, PIPE_V, false> _tmp_sevent_ready_ubin_1;
    SEvent<PIPE_V, PIPE_MTE2, true> _tmp_sevent_valid_ubin_2;
    SEvent<PIPE_MTE2, PIPE_V, false> _tmp_sevent_ready_ubin_2;
    SEvent<PIPE_MTE3, PIPE_V, true> _tmp_sevent_valid_ubout_0;
    SEvent<PIPE_V, PIPE_MTE3, false> _tmp_sevent_ready_ubout_0;
    SEvent<PIPE_MTE3, PIPE_V, true> _tmp_sevent_valid_ubout_1;
    SEvent<PIPE_V, PIPE_MTE3, false> _tmp_sevent_ready_ubout_1;
    GlobalTensor<float> d_color_norm; d_color_norm.SetGlobalBuffer((__gm__ float*) d_color_norm_);
    GlobalTensor<float> render_color; render_color.SetGlobalBuffer((__gm__ float*) render_color_);
    GlobalTensor<float> gs_duplicated_features; gs_duplicated_features.SetGlobalBuffer((__gm__ float*) gs_duplicated_features_);
    GlobalTensor<float> gs_duplicated_rgbd; gs_duplicated_rgbd.SetGlobalBuffer((__gm__ float*) gs_duplicated_rgbd_);
    GlobalTensor<int> tile_gs_num; tile_gs_num.SetGlobalBuffer((__gm__ int*) tile_gs_num_);
    GlobalTensor<int> tile_gs_start_pos; tile_gs_start_pos.SetGlobalBuffer((__gm__ int*) tile_gs_start_pos_);
    GlobalTensor<int> sort_gather_gauss_idx; sort_gather_gauss_idx.SetGlobalBuffer((__gm__ int*) sort_gather_gauss_idx_);
    GlobalTensor<int> lb_sched; lb_sched.SetGlobalBuffer((__gm__ int*) lb_sched_);
    GlobalTensor<float> v_weight; v_weight.SetGlobalBuffer((__gm__ float*) v_weight_);
    GlobalTensor<float> bg_color; bg_color.SetGlobalBuffer((__gm__ float*) bg_color_);
    GlobalTensor<float> weight_background_gm; weight_background_gm.SetGlobalBuffer((__gm__ float*) weight_background_);
    GlobalTensor<float> opacity; opacity.SetGlobalBuffer((__gm__ float*) opacity_);
    GlobalTensor<float> vi; vi.SetGlobalBuffer((__gm__ float*) vi_);
    GlobalTensor<float> v_alpha; v_alpha.SetGlobalBuffer((__gm__ float*) v_alpha_);
    GlobalTensor<float> d_weight_background; d_weight_background.SetGlobalBuffer((__gm__ float*) d_weight_background_);
    GlobalTensor<float> d_gs; d_gs.SetGlobalBuffer((__gm__ float*) d_gs_);
    GlobalTensor<float> d_opacity; d_opacity.SetGlobalBuffer((__gm__ float*) d_opacity_);
    GlobalTensor<float> d_vi; d_vi.SetGlobalBuffer((__gm__ float*) d_vi_);
    GlobalTensor<float> alpha_max_out; alpha_max_out.SetGlobalBuffer((__gm__ float*) alpha_max_out_);
    GlobalTensor<float> grad_abs_out; grad_abs_out.SetGlobalBuffer((__gm__ float*) grad_abs_out_);
    // pipe_ptr->Reset();
    // OccupyMMTE1Events();
    // END: Auto inserted buffers/events/GMTensors
    // ----- User's codes start from here -----
    int color_grad_channel_num = render_channel_num + 1;
    int total_output_channel_num = render_channel_num + 6;
    LocalTensor<bfloat16_t> pixel_feature_l1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(Align16B(6) * cal_pixel);
    LocalTensor<bfloat16_t> gs_feature_l1_vec1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(Align16B(6) * 1728);
    LocalTensor<bfloat16_t> gs_color_l1_vec1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(16 * 1728);
    LocalTensor<bfloat16_t> d_color_l1_vec1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(16 * cal_pixel);
    DBuff<bfloat16_t, TPosition::A1> alpha_l1; alpha_l1.Init(48 * cal_pixel);
    LocalTensor<bfloat16_t> d_alpha0_l1 = AllocateLocalTensor<TPosition::A1, bfloat16_t>(384 * cal_pixel);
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
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    float weight_background = 0.1f;
    int d_gs_total_count = (render_channel_num + 6)*batch_size*camera_num*gauss_num;
    r = (float) bg_color.GetValue(0);
    g = (float) bg_color[1].GetValue(0);
    b = (float) bg_color[2].GetValue(0);
    weight_background = (float) weight_background_gm.GetValue(0);
    Simt::VF_CALL<zero_d_gs_simt>(Simt::Dim3{2048, 1, 1}, (__gm__ float*) (d_gs).GetPhyAddr(), d_gs_total_count, GetBlockIdx(), 2*GetBlockNum());
    ALLVEC_READY(1, PIPE_MTE3);
    Simt::VF_CALL<compute_pixel_feature_simt>(Simt::Dim3{256, 1, 1}, (__ubuf__ bfloat16_t*) (pixel_feature).GetPhyAddr(), tile_size);
    ALLVEC_WAIT(1, PIPE_S);
    VEC_READY(5, PIPE_MTE3);
    VEC_READY(5, PIPE_MTE3);
    int cnt = 0;
    int gs_sta_pos = 0;
    int tile_num = 0;
    int start_tile_idx = 0;
    int tile_id = 0;
    int gs_num = 0;
    int tile_total_gs_num = 0;
    int gs_chunk_offset = 0;
    int valid_gs_num = 0;
    int valid_gs_num_ceil = 0;
    int m = 0;
    int tail_gs_num = 0;
    int pixel_feature_init_vec = 0;
    int outter_loop_time = 0;
    int loop_gs_num = 0;
    int gs_pos = 0;
    int pingpong_idx = 0;
    int grad_local_count = 0;
    int sort_tile_start_pos = 0;
    int sort_offset_zero = 0;
    int actual_gs = 0;
    int loop_time = 0;
    uint64_t batch_camera_base_u64 = 0;
    uint64_t d_gs_base_offset_u64 = 0;
    uint64_t alpha_base_offset_u64 = 0;
    uint64_t gather_base_u64 = 0;
    uint64_t grad_abs_base_offset_u64 = 0;
    for (int batch_idx = 0; batch_idx < batch_size; batch_idx += 1) {
        for (int camera_idx = 0; camera_idx < camera_num; camera_idx += 1) {
            batch_camera_base_u64 = (uint64_t) batch_idx*camera_num + camera_idx;
            d_gs_base_offset_u64 = (uint64_t) batch_camera_base_u64*gauss_num*total_output_channel_num;
            grad_abs_base_offset_u64 = (uint64_t) 2*batch_camera_base_u64*gauss_num;
            alpha_base_offset_u64 = (uint64_t) batch_camera_base_u64*gauss_num;
            gather_base_u64 = (uint64_t) batch_camera_base_u64*total_gauss_all_tiles;
            actual_gs = (int) tile_gs_start_pos[batch_idx * camera_num * num_tile + camera_idx * num_tile + (num_tile - 1)].GetValue(0);
            sort_offset_zero = (int) -actual_gs + total_gauss_all_tiles;
            // 加固：垃圾索引不得变成野 GM 地址（负 id 转 uint64 会指向未映射区域）。
            sort_offset_zero = (int) Max(0, Min(sort_offset_zero, total_gauss_all_tiles - 1));
            tile_num = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + get_block_idx()].GetValue(0);
            start_tile_idx = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (((vector_core_num) / (2)) + get_block_idx())].GetValue(0);
            int cur_tile_idx = 0;
            for (int _break_flag = 0; _break_flag < 9999; _break_flag += 1) {
                if (tile_num > 0) {
                    tile_id = (int) lb_sched[batch_idx * camera_num * lb_sched_dim + camera_idx * lb_sched_dim + (cur_tile_idx + start_tile_idx + 2*((vector_core_num) / (2)))].GetValue(0);
                    tile_id = (int) Max(0, Min(tile_id, num_tile - 1));
                    tile_total_gs_num = (int) tile_gs_num[batch_idx * camera_num * num_tile + camera_idx * num_tile + tile_id].GetValue(0);
                    tile_total_gs_num = (int) Max(0, Min(tile_total_gs_num, total_gauss_all_tiles));
                    gs_num = (int) -gs_chunk_offset + tile_total_gs_num;
                    valid_gs_num = (int) Min(gs_num, 1728);
                    valid_gs_num_ceil = (int) Align64B(valid_gs_num);
                    gs_num = (int) gs_num - valid_gs_num;
                    if (tile_id != 0) {
                        gs_sta_pos = (int) tile_gs_start_pos[batch_idx * camera_num * num_tile + camera_idx * num_tile + (tile_id - 1)].GetValue(0);
                        sort_tile_start_pos = (int) tile_gs_start_pos[batch_idx * camera_num * num_tile + camera_idx * num_tile + (tile_id - 1)].GetValue(0);
                    } else {
                        gs_sta_pos = (int) 0;
                        sort_tile_start_pos = (int) 0;
                    }
                    sort_tile_start_pos = sort_tile_start_pos + sort_offset_zero;
                    sort_tile_start_pos = (int) Max(0, Min(sort_tile_start_pos, total_gauss_all_tiles - 1));
                    gs_sta_pos = gs_sta_pos + gs_chunk_offset;
                }
                WAIT_CUBE(0, PIPE_S);
                if (tile_num > 0) {
                    LocalTensor<float> _tmp_tensor_156 = gs_attr_ub.get(cnt);
                    _tmp_sevent_valid_ubin_0.wait();
                    // 空 tile 的 blockLen==0 && srcStride!=0 会退化 DMA 描述符（SU_CCU_ADDR_ERR_T0），必须跳过。
                    if (valid_gs_num_ceil > 0 && gs_sta_pos >= 0 && gs_sta_pos + valid_gs_num <= total_gauss_all_tiles) {
                        GM2UBPAD(_tmp_tensor_156, gs_duplicated_features[batch_idx * camera_num * 6 * total_gauss_all_tiles + camera_idx * 6 * total_gauss_all_tiles + gs_sta_pos], 6, 4*valid_gs_num_ceil, 4*total_gauss_all_tiles - 4*valid_gs_num_ceil, ((1728 - valid_gs_num_ceil) / (8)));
                    }
                    GM2UBPAD(weight_ub, render_color[batch_idx * camera_num * num_tile * render_channel_num_plus_one * cal_pixel + camera_idx * num_tile * render_channel_num_plus_one * cal_pixel + tile_id * render_channel_num_plus_one * cal_pixel + render_channel_num * cal_pixel], 1, 4*cal_pixel, 0, ((0) / (8)));
                    _tmp_sevent_ready_ubin_0.set();
                    _tmp_sevent_ready_ubin_0.wait();
                    if (get_subblockid() == 0) {
                        LocalTensor<float> _tmp_tensor_183 = gs_attr_ub.get(cnt);
                        _tmp_sevent_valid_ubout_0.wait();
                        stage1_compute_gs_feature_vf((__ubuf__ float*) (_tmp_tensor_183).GetPhyAddr(), (__ubuf__ bfloat16_t*) (gs_feature_local).GetPhyAddr(), valid_gs_num);
                        _tmp_sevent_ready_ubout_0.set();
                        _tmp_sevent_ready_ubout_0.wait();
                        UB2L1_ND2NZ(gs_feature_l1_vec1, gs_feature_local, Align16B(6), 1728, 6, valid_gs_num_ceil, 1728);
                        _tmp_sevent_valid_ubout_0.set();
                    } else {
                        _tmp_sevent_valid_ubin_1.wait();
                        if (valid_gs_num_ceil > 0 && gs_sta_pos >= 0 && gs_sta_pos + valid_gs_num <= total_gauss_all_tiles) {
                            GM2UBPAD(gs_rgbd, gs_duplicated_rgbd[batch_idx * camera_num * render_channel_num_plus_one * total_gauss_all_tiles + camera_idx * render_channel_num_plus_one * total_gauss_all_tiles + gs_sta_pos], render_channel_num, 4*valid_gs_num_ceil, 4*total_gauss_all_tiles - 4*valid_gs_num_ceil, ((1728 - valid_gs_num_ceil) / (8)));
                        }
                        _tmp_sevent_ready_ubin_1.set();
                        _tmp_sevent_ready_ubin_1.wait();
                        _tmp_sevent_valid_ubout_0.wait();
                        stage1_compute_gs_color_vf((__ubuf__ float*) (gs_rgbd).GetPhyAddr(), (__ubuf__ bfloat16_t*) (gs_color_local).GetPhyAddr(), valid_gs_num, render_channel_num);
                        _tmp_sevent_ready_ubout_0.set();
                        _tmp_sevent_ready_ubout_0.wait();
                        UB2L1_ND2NZ(gs_color_l1_vec1, gs_color_local, 16, 1728, color_grad_channel_num, valid_gs_num_ceil, 1728);
                        _tmp_sevent_valid_ubout_0.set();
                        _tmp_sevent_valid_ubout_0.wait();
                        if (gs_chunk_offset == 0) {
                            _tmp_sevent_valid_ubin_2.wait();
                            GM2UBPAD(v_weight_ub, v_weight[batch_idx * camera_num * num_tile * weight_dim * cal_pixel + camera_idx * num_tile * weight_dim * cal_pixel + tile_id * weight_dim * cal_pixel], weight_dim, 4*cal_pixel, 0, ((0) / (8)));
                            GM2UBPAD(render_color_ub, render_color[batch_idx * camera_num * num_tile * render_channel_num_plus_one * cal_pixel + camera_idx * num_tile * render_channel_num_plus_one * cal_pixel + tile_id * render_channel_num_plus_one * cal_pixel], render_channel_num_plus_one, 4*cal_pixel, 0, ((0) / (8)));
                            GM2UBPAD(d_color_norm_ub, d_color_norm[batch_idx * camera_num * num_tile * render_channel_num * cal_pixel + camera_idx * num_tile * render_channel_num * cal_pixel + tile_id * render_channel_num * cal_pixel], render_channel_num, 4*cal_pixel, 0, ((0) / (8)));
                            if (use_alpha_grad != 0) {
                                // v_alpha 复用 render_color_ub 的空闲通道（rcn+1）：VECCALC 分组已无余量，
                                // 新申请缓冲会与 d_color_local 别名。
                                LocalTensor<float> v_alpha_ub = render_color_ub[render_channel_num_plus_one * cal_pixel];
                                GM2UBPAD(v_alpha_ub, v_alpha[batch_idx * camera_num * num_tile * weight_dim * cal_pixel + camera_idx * num_tile * weight_dim * cal_pixel + tile_id * weight_dim * cal_pixel], weight_dim, 4*cal_pixel, 0, ((0) / (8)));
                            }
                            _tmp_sevent_ready_ubin_2.set();
                            _tmp_sevent_ready_ubin_2.wait();
                            _tmp_sevent_valid_ubout_1.wait();
                            stage2_compute_d_color_vf((__ubuf__ float*) (render_color_ub).GetPhyAddr(), (__ubuf__ float*) (d_color_norm_ub).GetPhyAddr(), (__ubuf__ float*) (v_weight_ub).GetPhyAddr(), (__ubuf__ float*) (render_color_ub[render_channel_num_plus_one * cal_pixel]).GetPhyAddr(), (__ubuf__ bfloat16_t*) (d_color_local).GetPhyAddr(), weight_background, cal_pixel, render_channel_num, use_weight_loss, use_alpha_grad, r, g, b);
                            _tmp_sevent_ready_ubout_1.set();
                            _tmp_sevent_ready_ubout_1.wait();
                            UB2L1_ND2NZ(d_color_l1_vec1, d_color_local, 16, cal_pixel, color_grad_channel_num, cal_pixel, cal_pixel);
                            _tmp_sevent_valid_ubin_2.set();
                            _tmp_sevent_valid_ubout_1.set();
                        }
                        _tmp_sevent_ready_ubout_0.set();
                        _tmp_sevent_ready_ubout_0.wait();
                        if (pixel_feature_init_vec == 0) {
                            pixel_feature_init_vec = (int) 1;
                            UB2L1_ND2NZ(pixel_feature_l1, pixel_feature, Align16B(6), cal_pixel, 6, cal_pixel, cal_pixel);
                        }
                        _tmp_sevent_valid_ubin_1.set();
                        _tmp_sevent_valid_ubout_0.set();
                    }
                    _tmp_sevent_valid_ubin_0.set();
                }
                VEC_READY(1, PIPE_MTE3);
                if (tile_num > 0) {
                    outter_loop_time = (int) CeilDiv(valid_gs_num, 384);
                    loop_gs_num = (int) 384;
                    for (int outter_idx = 0; outter_idx < outter_loop_time; outter_idx += 1) {
                        if (outter_idx == (outter_loop_time - 1)) {
                            loop_gs_num = (int) -384*outter_idx + valid_gs_num;
                        }
                        loop_time = (int) CeilDiv(loop_gs_num, 48);
                        tail_gs_num = (int) 24;
                        grad_local_count = (int) 0;
                        for (int idx = 0; idx < loop_time; idx += 1) {
                            m = (int) 48*idx;
                            WAIT_CUBE(2, PIPE_S);
                            tail_gs_num = (int) loop_gs_num - m - ((48*get_subblockid()) / (2));
                            if (tail_gs_num > 24) {
                                tail_gs_num = (int) 24;
                            }
                            if (tail_gs_num > 0) {
                                LocalTensor<bfloat16_t> _tmp_tensor_516 = alpha_ub.get(pingpong_idx);
                                LocalTensor<bfloat16_t> _tmp_tensor_517 = dalpha_ub.get(pingpong_idx);
                                LocalTensor<bfloat16_t> _tmp_tensor_518 = dalpha0_ub.get(pingpong_idx);
                                _tmp_devent_valid_ubout_3.wait();
                                stage4_compute_d_alpha0_vf((__ubuf__ bfloat16_t*) (_tmp_tensor_516).GetPhyAddr(), (__ubuf__ bfloat16_t*) (_tmp_tensor_517).GetPhyAddr(), (__ubuf__ bfloat16_t*) (_tmp_tensor_518).GetPhyAddr(), (__ubuf__ half*) (alpha_max_local_ub).GetPhyAddr(), (__ubuf__ float*) (weight_ub).GetPhyAddr(), tail_gs_num, cal_pixel, grad_local_count);
                                LocalTensor<bfloat16_t> _tmp_tensor_578 = dalpha0_ub.get(pingpong_idx);
                                LocalTensor<float> _tmp_tensor_579 = gs_attr_ub.get(cnt);
                                stage4_compute_grad_abs_vf((__ubuf__ bfloat16_t*) (_tmp_tensor_578).GetPhyAddr(), (__ubuf__ float*) (_tmp_tensor_579).GetPhyAddr(), (__ubuf__ bfloat16_t*) (pixel_feature).GetPhyAddr(), (__ubuf__ float*) (grad_abs_local_ub).GetPhyAddr(), tail_gs_num, m + 384*outter_idx + ((48*get_subblockid()) / (2)), cal_pixel, grad_local_count);
                                grad_local_count = grad_local_count + tail_gs_num;
                                _tmp_devent_ready_ubout_3.set();
                                _tmp_devent_ready_ubout_3.wait();
                                UB2L1_ND2NZ(d_alpha0_l1[(m + ((48*get_subblockid()) / (2))) * 16 + 0 * 384], dalpha0_ub.get(pingpong_idx), 384, cal_pixel, 24, cal_pixel, cal_pixel);
                                _tmp_devent_valid_ubout_3.set();
                            }
                            pingpong_idx = pingpong_idx + 1;
                            VEC_READY(5, PIPE_MTE3);
                        }
                        gs_pos = (int) gs_chunk_offset + 384*outter_idx + ((384*get_subblockid()) / (2));
                        tail_gs_num = (int) loop_gs_num - ((384*get_subblockid()) / (2));
                        if (tail_gs_num > 192) {
                            tail_gs_num = (int) 192;
                        }
                        VEC_READY(3, PIPE_MTE3);
                        WAIT_CUBE(4, PIPE_S);
                        _tmp_devent_valid_ubout_2.wait();
                        Simt::VF_CALL<atomic_add_scatter_color_simt>(Simt::Dim3{512, 1, 1}, (__gm__ int*) (sort_gather_gauss_idx).GetPhyAddr(), (__ubuf__ float*) (d_gs_color_ub).GetPhyAddr(), (__ubuf__ float*) (grad_abs_local_ub).GetPhyAddr(), (__ubuf__ half*) (alpha_max_local_ub).GetPhyAddr(), (__gm__ float*) (d_gs).GetPhyAddr(), (__gm__ float*) (grad_abs_out).GetPhyAddr(), (__gm__ float*) (alpha_max_out).GetPhyAddr(), d_gs_base_offset_u64, grad_abs_base_offset_u64, alpha_base_offset_u64, gather_base_u64, sort_tile_start_pos, gs_pos, tail_gs_num, gs_chunk_offset + 384*outter_idx + ((48*get_subblockid()) / (2)), grad_local_count, gauss_num, render_channel_num, 16, total_gauss_all_tiles);
                        WAIT_CUBE(6, PIPE_S);
                        if (tail_gs_num > 0) {
                            if (accuracy_backward == 0) {
                                LocalTensor<float> _tmp_tensor_681 = gs_attr_ub.get(cnt);
                                stage6_compute_final_gradients_vf((__ubuf__ float*) (d_gs_feature_ub).GetPhyAddr(), (__ubuf__ float*) (_tmp_tensor_681).GetPhyAddr(), (__ubuf__ float*) (d_gs_output).GetPhyAddr(), tail_gs_num, 384*outter_idx + ((384*get_subblockid()) / (2)));
                            } else {
                                LocalTensor<float> _tmp_tensor_774 = gs_attr_ub.get(cnt);
                                stage6_compute_final_gradients_acc_vf((__ubuf__ float*) (d_gs_feature_ub).GetPhyAddr(), (__ubuf__ float*) (_tmp_tensor_774).GetPhyAddr(), (__ubuf__ float*) (d_gs_output).GetPhyAddr(), tail_gs_num, 384*outter_idx + ((384*get_subblockid()) / (2)));
                            }
                            Simt::VF_CALL<atomic_add_scatter_feature_simt>(Simt::Dim3{512, 1, 1}, (__gm__ int*) (sort_gather_gauss_idx).GetPhyAddr(), (__ubuf__ float*) (d_gs_output).GetPhyAddr(), (__gm__ float*) (d_gs).GetPhyAddr(), d_gs_base_offset_u64, gather_base_u64, sort_tile_start_pos, gs_pos, tail_gs_num, gauss_num, total_gauss_all_tiles);
                        }
                        _tmp_devent_ready_ubout_2.set();
                        _tmp_devent_ready_ubout_2.wait();
                        _tmp_devent_valid_ubout_2.set();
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
                cnt = cnt + 1;
                if (tile_num <= 0) {
                    break;
                }
            }
        }
    }
    WAIT_CUBE(0, PIPE_S);
    WAIT_CUBE(0, PIPE_S);
    ALLVEC_READY(2, PIPE_MTE3);
    ALLVEC_WAIT(2, PIPE_S);
    Simt::VF_CALL<split_alpha_grad_simt>(Simt::Dim3{2048, 1, 1}, (__gm__ float*) (d_gs).GetPhyAddr(), (__gm__ float*) (opacity).GetPhyAddr(), (__gm__ float*) (vi).GetPhyAddr(), (__gm__ float*) (d_opacity).GetPhyAddr(), (__gm__ float*) (d_vi).GetPhyAddr(), batch_size, camera_num, gauss_num, total_output_channel_num, GetBlockIdx(), 2*GetBlockNum());
    // dL/d(weight_background)：alpha = (denom-wb)/denom 与背景合成都依赖 wb。
    Simt::VF_CALL<accumulate_d_weight_background_simt>(Simt::Dim3{1024, 1, 1}, (__gm__ float*) (d_color_norm).GetPhyAddr(), (__gm__ float*) (render_color).GetPhyAddr(), (__gm__ float*) (v_weight).GetPhyAddr(), (__gm__ float*) (v_alpha).GetPhyAddr(), (__gm__ int*) (tile_gs_num).GetPhyAddr(), (__gm__ float*) (bg_color).GetPhyAddr(), (__gm__ float*) (d_weight_background).GetPhyAddr(), weight_background, GetBlockIdx(), 2*GetBlockNum(), batch_size, camera_num, num_tile, cal_pixel, render_channel_num, use_weight_loss, use_alpha_grad);

    // Auto generated code. Readability is not guaranteed.
}
