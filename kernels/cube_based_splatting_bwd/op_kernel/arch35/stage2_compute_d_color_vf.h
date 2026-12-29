#pragma once
#include "tensorutils.h"

#ifdef __CCE_AICORE__
static constexpr MicroAPI::CastTrait stage2_compute_d_color_vf_cfg_zero = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT };
#endif

__aicore__ inline void stage2_compute_d_color_vf(__ubuf__ float* render_color_ub, __ubuf__ float* d_color_norm_ub, __ubuf__ float* v_weight_ub, __ubuf__ float* v_alpha_ub, __ubuf__ bfloat16_t* d_color_out, const float &weight_background, const int &cal_pixel, const int &render_channel_num, const int &use_weight_loss, const int &use_alpha_grad, const float &r, const float &g, const float &b){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_1 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> color_regs[8];
        MicroAPI::RegTensor<float> d_norm_regs[8];
        MicroAPI::RegTensor<float> d_color_regs[8];
        MicroAPI::RegTensor<bfloat16_t> d_color_bfloat16_regs[8];
        MicroAPI::RegTensor<float> d_weight_reg;
        MicroAPI::RegTensor<bfloat16_t> d_weight_bfloat16_reg;
        MicroAPI::RegTensor<float> denom_reg;
        MicroAPI::RegTensor<float> denom_square_reg;
        MicroAPI::RegTensor<float> v_weight_reg;
        MicroAPI::RegTensor<float> v_alpha_reg;
        MicroAPI::RegTensor<float> dot_reg;
        MicroAPI::RegTensor<float> prod_regs[8];
        MicroAPI::MaskReg mask = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        float br = 0;
        float bg = 0;
        float bb = 0;
        br = (float) r*weight_background;
        bg = (float) g*weight_background;
        bb = (float) b*weight_background;
        for (uint16_t i = (uint16_t)0; i < (uint16_t)Align16B(cal_pixel); i += (uint16_t)64) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(denom_reg, render_color_ub + render_channel_num * cal_pixel + i);
            MicroAPI::Adds(denom_reg, denom_reg, weight_background, _tmp_maskreg_0);
            //use eps(0.0001f) to avoid denom_reg too small to cause the div abnormal.
            MicroAPI::Maxs(denom_reg, denom_reg, 0.0001f, _tmp_maskreg_0);
            MicroAPI::Mul(denom_square_reg, denom_reg, denom_reg, _tmp_maskreg_0);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(v_weight_reg, v_weight_ub + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[0], render_color_ub + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[1], render_color_ub + 1 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[2], render_color_ub + 2 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[3], render_color_ub + 3 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[4], render_color_ub + 4 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[5], render_color_ub + 5 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[6], render_color_ub + 6 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[7], render_color_ub + 7 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[0], d_color_norm_ub + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[1], d_color_norm_ub + 1 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[2], d_color_norm_ub + 2 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[3], d_color_norm_ub + 3 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[4], d_color_norm_ub + 4 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[5], d_color_norm_ub + 5 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[6], d_color_norm_ub + 6 * cal_pixel + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(d_norm_regs[7], d_color_norm_ub + 7 * cal_pixel + i);
            MicroAPI::Div(d_color_regs[0], d_norm_regs[0], denom_reg, _tmp_maskreg_0);
            MicroAPI::Div(d_color_regs[1], d_norm_regs[1], denom_reg, _tmp_maskreg_0);
            MicroAPI::Div(d_color_regs[2], d_norm_regs[2], denom_reg, _tmp_maskreg_0);
            MicroAPI::Div(d_color_regs[3], d_norm_regs[3], denom_reg, _tmp_maskreg_0);
            MicroAPI::Div(d_color_regs[4], d_norm_regs[4], denom_reg, _tmp_maskreg_0);
            MicroAPI::Div(d_color_regs[5], d_norm_regs[5], denom_reg, _tmp_maskreg_0);
            MicroAPI::Div(d_color_regs[6], d_norm_regs[6], denom_reg, _tmp_maskreg_0);
            MicroAPI::Div(d_color_regs[7], d_norm_regs[7], denom_reg, _tmp_maskreg_0);
            MicroAPI::Adds(color_regs[0], color_regs[0], br, _tmp_maskreg_0);
            MicroAPI::Adds(color_regs[1], color_regs[1], bg, _tmp_maskreg_0);
            MicroAPI::Adds(color_regs[2], color_regs[2], bb, _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[0], d_norm_regs[0], color_regs[0], _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[1], d_norm_regs[1], color_regs[1], _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[2], d_norm_regs[2], color_regs[2], _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[3], d_norm_regs[3], color_regs[3], _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[4], d_norm_regs[4], color_regs[4], _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[5], d_norm_regs[5], color_regs[5], _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[6], d_norm_regs[6], color_regs[6], _tmp_maskreg_0);
            MicroAPI::Mul(prod_regs[7], d_norm_regs[7], color_regs[7], _tmp_maskreg_0);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[0], d_color_regs[0], mask);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[1], d_color_regs[1], mask);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[2], d_color_regs[2], mask);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[3], d_color_regs[3], mask);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[4], d_color_regs[4], mask);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[5], d_color_regs[5], mask);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[6], d_color_regs[6], mask);
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_color_bfloat16_regs[7], d_color_regs[7], mask);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + i, d_color_bfloat16_regs[0], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + 1 * cal_pixel + i, d_color_bfloat16_regs[1], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + 2 * cal_pixel + i, d_color_bfloat16_regs[2], _tmp_maskreg_1);
            if (render_channel_num > 3) {
                MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + 3 * cal_pixel + i, d_color_bfloat16_regs[3], _tmp_maskreg_1);
                if (render_channel_num > 4) {
                    MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + 4 * cal_pixel + i, d_color_bfloat16_regs[4], _tmp_maskreg_1);
                    if (render_channel_num > 5) {
                        MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + 5 * cal_pixel + i, d_color_bfloat16_regs[5], _tmp_maskreg_1);
                        if (render_channel_num > 6) {
                            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + 6 * cal_pixel + i, d_color_bfloat16_regs[6], _tmp_maskreg_1);
                            if (render_channel_num > 7) {
                                MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + 7 * cal_pixel + i, d_color_bfloat16_regs[7], _tmp_maskreg_1);
                            }
                        }
                    }
                }
            }
            MicroAPI::Add(dot_reg, prod_regs[0], prod_regs[1], _tmp_maskreg_0);
            for (uint16_t j = (uint16_t)2; j < (uint16_t)render_channel_num; ++j) {
                if (j == 2) {
                    MicroAPI::Add(dot_reg, dot_reg, prod_regs[2], _tmp_maskreg_0);
                } else if (j == 3) {
                    MicroAPI::Add(dot_reg, dot_reg, prod_regs[3], _tmp_maskreg_0);
                } else if (j == 4) {
                    MicroAPI::Add(dot_reg, dot_reg, prod_regs[4], _tmp_maskreg_0);
                } else if (j == 5) {
                    MicroAPI::Add(dot_reg, dot_reg, prod_regs[5], _tmp_maskreg_0);
                } else if (j == 6) {
                    MicroAPI::Add(dot_reg, dot_reg, prod_regs[6], _tmp_maskreg_0);
                } else if (j == 7) {
                    MicroAPI::Add(dot_reg, dot_reg, prod_regs[7], _tmp_maskreg_0);
                }
            }
            MicroAPI::Muls(d_weight_reg, dot_reg, -1.0f, _tmp_maskreg_0);
            MicroAPI::Div(d_weight_reg, d_weight_reg, denom_square_reg, _tmp_maskreg_0);
            if (use_weight_loss != 0) {
                MicroAPI::Add(d_weight_reg, d_weight_reg, v_weight_reg, _tmp_maskreg_0);
            }
            if (use_alpha_grad != 0) {
                // alpha = 1 - wb/denom  =>  dL/ddenom += v_alpha * wb / denom^2
                MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(v_alpha_reg, v_alpha_ub + i);
                MicroAPI::Muls(v_alpha_reg, v_alpha_reg, weight_background, _tmp_maskreg_0);
                MicroAPI::Div(v_alpha_reg, v_alpha_reg, denom_square_reg, _tmp_maskreg_0);
                MicroAPI::Add(d_weight_reg, d_weight_reg, v_alpha_reg, _tmp_maskreg_0);
            }
            MicroAPI::Cast<bfloat16_t, float, stage2_compute_d_color_vf_cfg_zero>(d_weight_bfloat16_reg, d_weight_reg, mask);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(d_color_out + render_channel_num * cal_pixel + i, d_weight_bfloat16_reg, _tmp_maskreg_1);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
        }
    }
}

