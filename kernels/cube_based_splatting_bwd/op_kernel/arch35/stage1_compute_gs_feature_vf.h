#pragma once
#include "tensorutils.h"

#ifdef __CCE_AICORE__
static constexpr MicroAPI::CastTrait stage1_compute_gs_feature_vf_cfg_zero = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND };
#endif

__aicore__ inline void stage1_compute_gs_feature_vf(__ubuf__ float* gs_attr_ub, __ubuf__ bfloat16_t* gs_feature_out, const int &valid_gs_num){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_1 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> attr_regs[6];
        MicroAPI::RegTensor<float> compute_regs[9];
        MicroAPI::RegTensor<float> feature_regs[6];
        MicroAPI::RegTensor<bfloat16_t> feature_regs_bfloat16[6];
        MicroAPI::MaskReg mask = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        for (uint16_t i = (uint16_t)0; i < (uint16_t)Align16B(valid_gs_num); i += (uint16_t)64) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[0], gs_attr_ub + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[1], gs_attr_ub + 1 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[2], gs_attr_ub + 2 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[3], gs_attr_ub + 3 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[4], gs_attr_ub + 4 * 1728 + i);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(attr_regs[5], gs_attr_ub + 5 * 1728 + i);
            MicroAPI::Mul(compute_regs[0], attr_regs[1], attr_regs[3], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[1], attr_regs[2], attr_regs[4], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[2], attr_regs[1], attr_regs[4], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[3], attr_regs[2], attr_regs[5], _tmp_maskreg_0);
            MicroAPI::Muls(compute_regs[4], attr_regs[4], -0.3525f, _tmp_maskreg_0);
            MicroAPI::Muls(compute_regs[5], attr_regs[5], -0.17625f, _tmp_maskreg_0);
            MicroAPI::Add(compute_regs[0], compute_regs[0], compute_regs[1], _tmp_maskreg_0);
            MicroAPI::Add(compute_regs[2], compute_regs[2], compute_regs[3], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[4], attr_regs[0], compute_regs[4], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[5], attr_regs[0], compute_regs[5], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[6], attr_regs[1], compute_regs[0], _tmp_maskreg_0);
            MicroAPI::Mul(compute_regs[7], attr_regs[2], compute_regs[2], _tmp_maskreg_0);
            MicroAPI::Muls(compute_regs[0], compute_regs[0], 0.3525f, _tmp_maskreg_0);
            MicroAPI::Mul(feature_regs[1], attr_regs[0], compute_regs[0], _tmp_maskreg_0);
            MicroAPI::Muls(compute_regs[2], compute_regs[2], 0.3525f, _tmp_maskreg_0);
            MicroAPI::Mul(feature_regs[2], attr_regs[0], compute_regs[2], _tmp_maskreg_0);
            MicroAPI::Add(compute_regs[6], compute_regs[6], compute_regs[7], _tmp_maskreg_0);
            MicroAPI::Muls(compute_regs[6], compute_regs[6], -0.17625f, _tmp_maskreg_0);
            MicroAPI::Adds(compute_regs[6], compute_regs[6], 0.7729f, _tmp_maskreg_0);
            MicroAPI::Mul(feature_regs[0], attr_regs[0], compute_regs[6], _tmp_maskreg_0);
            MicroAPI::Muls(compute_regs[8], attr_regs[3], -0.17625f, _tmp_maskreg_0);
            MicroAPI::Mul(feature_regs[3], attr_regs[0], compute_regs[8], _tmp_maskreg_0);
            MicroAPI::Copy(feature_regs[4], compute_regs[4], _tmp_maskreg_0);
            MicroAPI::Copy(feature_regs[5], compute_regs[5], _tmp_maskreg_0);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_feature_vf_cfg_zero>(feature_regs_bfloat16[0], feature_regs[0], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_feature_vf_cfg_zero>(feature_regs_bfloat16[1], feature_regs[1], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_feature_vf_cfg_zero>(feature_regs_bfloat16[2], feature_regs[2], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_feature_vf_cfg_zero>(feature_regs_bfloat16[3], feature_regs[3], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_feature_vf_cfg_zero>(feature_regs_bfloat16[4], feature_regs[4], mask);
            MicroAPI::Cast<bfloat16_t, float, stage1_compute_gs_feature_vf_cfg_zero>(feature_regs_bfloat16[5], feature_regs[5], mask);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + i, feature_regs_bfloat16[0], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 1 * 1728 + i, feature_regs_bfloat16[1], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 2 * 1728 + i, feature_regs_bfloat16[2], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 3 * 1728 + i, feature_regs_bfloat16[3], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 4 * 1728 + i, feature_regs_bfloat16[4], _tmp_maskreg_1);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(gs_feature_out + 5 * 1728 + i, feature_regs_bfloat16[5], _tmp_maskreg_1);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
        }
    }
}
