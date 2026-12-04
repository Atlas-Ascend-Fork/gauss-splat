#pragma once
#include "tensorutils.h"

static constexpr MicroAPI::CastTrait process_cube_vf_cfg_zero = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT };

__aicore__ inline void process_cube_vf(__ubuf__ float* gs_attr_ub, __ubuf__ float* gs_rgbd_ub, __ubuf__ bfloat16_t* gs_feature_out, __ubuf__ bfloat16_t* gs_color_out, const int &valid_gs_num, const int &render_channel_num){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_1 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> attr_regs[6];
        MicroAPI::RegTensor<float> compute_regs[12];
        MicroAPI::RegTensor<float> feature_regs[6];
        MicroAPI::RegTensor<bfloat16_t> feature_regs_bfloat16[6];
        MicroAPI::RegTensor<float> linear_a_reg;
        MicroAPI::RegTensor<float> neg_linear_a_reg;
        MicroAPI::RegTensor<float> alpha_factor_reg;
        MicroAPI::RegTensor<float> linear_b_reg;
        MicroAPI::RegTensor<float> neg_half_reg;
        MicroAPI::MaskReg mask = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> color_regs[8];
        MicroAPI::RegTensor<bfloat16_t> color_regs_bfloat16[8];
        MicroAPI::RegTensor<bfloat16_t> weight_reg_bfloat16;
        MicroAPI::Duplicate(linear_a_reg, 0.3525f, _tmp_maskreg_0);
        MicroAPI::Duplicate(neg_linear_a_reg, -0.3525f, _tmp_maskreg_0);
        MicroAPI::Duplicate(alpha_factor_reg, -0.17625f, _tmp_maskreg_0);
        MicroAPI::Duplicate(linear_b_reg, 0.7729f, _tmp_maskreg_0);
        MicroAPI::Duplicate(neg_half_reg, -0.5f, _tmp_maskreg_0);
        MicroAPI::Duplicate(weight_reg_bfloat16, (bfloat16_t)1.0f, _tmp_maskreg_1);
        for (uint16_t i = (uint16_t)0; i < (uint16_t)Align16B(valid_gs_num); i += (uint16_t)64) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[0], gs_attr_ub + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[1], gs_attr_ub + 1 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[2], gs_attr_ub + 2 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[3], gs_attr_ub + 3 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[4], gs_attr_ub + 4 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[5], gs_attr_ub + 5 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[0], gs_rgbd_ub + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[1], gs_rgbd_ub + 1 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[2], gs_rgbd_ub + 2 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[3], gs_rgbd_ub + 3 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[4], gs_rgbd_ub + 4 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[5], gs_rgbd_ub + 5 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[6], gs_rgbd_ub + 6 * 1152 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[7], gs_rgbd_ub + 7 * 1152 + i);
            MicroAPI::Mul(compute_regs[0], attr_regs[1], attr_regs[3], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[1], attr_regs[2], attr_regs[4], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[2], attr_regs[1], attr_regs[4], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[3], attr_regs[2], attr_regs[5], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[4], attr_regs[4], neg_linear_a_reg, _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[5], attr_regs[5], alpha_factor_reg, _tmp_maskreg_0);
            MicroAPI::Add(compute_regs[0], compute_regs[0], compute_regs[1], _tmp_maskreg_0);
            MicroAPI::Add(compute_regs[2], compute_regs[2], compute_regs[3], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[4], attr_regs[0], compute_regs[4], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[5], attr_regs[0], compute_regs[5], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[0], compute_regs[0], linear_a_reg, _tmp_maskreg_0);
            MicroAPI::Mul(feature_regs[1], attr_regs[0], compute_regs[0], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[2], compute_regs[2], linear_a_reg, _tmp_maskreg_0);
            MicroAPI::Mul(feature_regs[2], attr_regs[0], compute_regs[2], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[6], attr_regs[1], feature_regs[1], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[7], attr_regs[2], feature_regs[2], _tmp_maskreg_0);
            MicroAPI::Copy(compute_regs[1], compute_regs[6], _tmp_maskreg_0);
            MicroAPI::Copy(compute_regs[3], compute_regs[7], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[11], attr_regs[0], linear_b_reg, _tmp_maskreg_0);
            MicroAPI::Add(compute_regs[6], compute_regs[6], compute_regs[7], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[6], compute_regs[6], neg_half_reg, _tmp_maskreg_0);
            MicroAPI::Copy(feature_regs[0], compute_regs[11], _tmp_maskreg_0);
            MicroAPI::Add(feature_regs[0], feature_regs[0], compute_regs[6], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[8], attr_regs[3], alpha_factor_reg, _tmp_maskreg_0);
            MicroAPI::Mul(feature_regs[3], attr_regs[0], compute_regs[8], _tmp_maskreg_0);
            MicroAPI::Copy(feature_regs[4], compute_regs[4], _tmp_maskreg_0);
            MicroAPI::Copy(feature_regs[5], compute_regs[5], _tmp_maskreg_0);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(feature_regs_bfloat16[0], feature_regs[0], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(feature_regs_bfloat16[1], feature_regs[1], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(feature_regs_bfloat16[2], feature_regs[2], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(feature_regs_bfloat16[3], feature_regs[3], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(feature_regs_bfloat16[4], feature_regs[4], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(feature_regs_bfloat16[5], feature_regs[5], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[0], color_regs[0], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[1], color_regs[1], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[2], color_regs[2], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[3], color_regs[3], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[4], color_regs[4], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[5], color_regs[5], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[6], color_regs[6], mask);
            MicroAPI::Cast<bfloat16_t, float, process_cube_vf_cfg_zero>(color_regs_bfloat16[7], color_regs[7], mask);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + i, feature_regs_bfloat16[0], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 1 * 1152 + i, feature_regs_bfloat16[1], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 2 * 1152 + i, feature_regs_bfloat16[2], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 3 * 1152 + i, feature_regs_bfloat16[3], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 4 * 1152 + i, feature_regs_bfloat16[4], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 5 * 1152 + i, feature_regs_bfloat16[5], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + i, color_regs_bfloat16[0], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 1 * 1152 + i, color_regs_bfloat16[1], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 2 * 1152 + i, color_regs_bfloat16[2], _tmp_maskreg_1);
            if (render_channel_num > 3) {
                MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 3 * 1152 + i, color_regs_bfloat16[3], _tmp_maskreg_1);
                if (render_channel_num > 4) {
                    MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 4 * 1152 + i, color_regs_bfloat16[4], _tmp_maskreg_1);
                    if (render_channel_num > 5) {
                        MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 5 * 1152 + i, color_regs_bfloat16[5], _tmp_maskreg_1);
                        if (render_channel_num > 6) {
                            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 6 * 1152 + i, color_regs_bfloat16[6], _tmp_maskreg_1);
                            if (render_channel_num > 7) {
                                MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 7 * 1152 + i, color_regs_bfloat16[7], _tmp_maskreg_1);
                            }
                        }
                    }
                }
            }
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + render_channel_num * 1152 + i, weight_reg_bfloat16, _tmp_maskreg_1);
        }
    }
}

