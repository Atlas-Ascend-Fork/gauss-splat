#pragma once
#include "tensorutils.h"

#ifdef __CCE_AICORE__
static constexpr MicroAPI::CastTrait stage1_compute_gs_color_vf_cfg_zero = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT };
#endif

__aicore__ inline void stage1_compute_gs_color_vf(__ubuf__ float* gs_rgbd_ub, __ubuf__ bfloat16_t* gs_color_out, const int &valid_gs_num, const int &render_channel_num){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_1 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> color_regs[8];
        MicroAPI::RegTensor<bfloat16_t> color_regs_bfloat16[8];
        MicroAPI::RegTensor<bfloat16_t> weight_reg_bfloat16;
        MicroAPI::MaskReg mask = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> one_reg;
        MicroAPI::Duplicate(one_reg, 1.0f, _tmp_maskreg_0);
        for (uint16_t i = (uint16_t)0; i < (uint16_t)Align16B(valid_gs_num); i += (uint16_t)64) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[0], gs_rgbd_ub + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[1], gs_rgbd_ub + 1 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[2], gs_rgbd_ub + 2 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[3], gs_rgbd_ub + 3 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[4], gs_rgbd_ub + 4 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[5], gs_rgbd_ub + 5 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[6], gs_rgbd_ub + 6 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(color_regs[7], gs_rgbd_ub + 7 * 1728 + i);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[0], color_regs[0], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[1], color_regs[1], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[2], color_regs[2], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[3], color_regs[3], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[4], color_regs[4], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[5], color_regs[5], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[6], color_regs[6], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(color_regs_bfloat16[7], color_regs[7], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_color_vf_cfg_zero>(weight_reg_bfloat16, one_reg, mask);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + i, color_regs_bfloat16[0], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 1 * 1728 + i, color_regs_bfloat16[1], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 2 * 1728 + i, color_regs_bfloat16[2], _tmp_maskreg_1);
            if (render_channel_num > 3) {
                MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 3 * 1728 + i, color_regs_bfloat16[3], _tmp_maskreg_1);
                if (render_channel_num > 4) {
                    MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 4 * 1728 + i, color_regs_bfloat16[4], _tmp_maskreg_1);
                    if (render_channel_num > 5) {
                        MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 5 * 1728 + i, color_regs_bfloat16[5], _tmp_maskreg_1);
                        if (render_channel_num > 6) {
                            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 6 * 1728 + i, color_regs_bfloat16[6], _tmp_maskreg_1);
                            if (render_channel_num > 7) {
                                MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + 7 * 1728 + i, color_regs_bfloat16[7], _tmp_maskreg_1);
                            }
                        }
                    }
                }
            }
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_color_out + render_channel_num * 1728 + i, weight_reg_bfloat16, _tmp_maskreg_1);
        }
    }
}
