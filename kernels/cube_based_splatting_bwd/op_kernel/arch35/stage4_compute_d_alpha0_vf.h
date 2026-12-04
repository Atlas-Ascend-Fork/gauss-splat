#pragma once
#include "tensorutils.h"

#ifdef __CCE_AICORE__
static constexpr MicroAPI::CastTrait stage4_compute_d_alpha0_vf_default_castcfg = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT };
#endif

__aicore__ inline void stage4_compute_d_alpha0_vf(__ubuf__ bfloat16_t* alpha1_ub, __ubuf__ bfloat16_t* d_alpha1_ub, __ubuf__ bfloat16_t* d_alpha0_out, __ubuf__ half* alpha_max_out, __ubuf__ float* weight_ub, const int &valid_gs_num, const int &cal_pixel, const int &alpha_max_start_pos){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_2 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg _tmp_maskreg_1 = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<bfloat16_t> alpha1_reg;
        MicroAPI::RegTensor<bfloat16_t> d_alpha1_reg;
        MicroAPI::RegTensor<bfloat16_t> d_alpha0_reg;
        MicroAPI::RegTensor<bfloat16_t> alpha1_reg2;
        MicroAPI::RegTensor<bfloat16_t> d_alpha1_reg2;
        MicroAPI::RegTensor<bfloat16_t> d_alpha0_reg2;
        MicroAPI::RegTensor<bfloat16_t> alpha_compare_reg;
        MicroAPI::MaskReg mask = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg mask2 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<bfloat16_t> alpha1_reg3;
        MicroAPI::RegTensor<bfloat16_t> d_alpha1_reg3;
        MicroAPI::RegTensor<bfloat16_t> d_alpha0_reg3;
        MicroAPI::RegTensor<bfloat16_t> alpha1_reg4;
        MicroAPI::RegTensor<bfloat16_t> d_alpha1_reg4;
        MicroAPI::RegTensor<bfloat16_t> d_alpha0_reg4;
        MicroAPI::MaskReg mask3 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg mask4 = MicroAPI::CreateMask<bfloat16_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<half> alpha1_reg_half;
        MicroAPI::RegTensor<half> alpha1_reg_half2;
        MicroAPI::RegTensor<half> alpha1_reg_half3;
        MicroAPI::RegTensor<half> alpha1_reg_half4;
        MicroAPI::RegTensor<float> weight_float_reg1;
        MicroAPI::RegTensor<float> weight_float_reg2;
        MicroAPI::RegTensor<float> weight_float_reg3;
        MicroAPI::RegTensor<float> weight_float_reg4;
        MicroAPI::RegTensor<half> weight_half_reg1;
        MicroAPI::RegTensor<half> weight_half_reg2;
        MicroAPI::RegTensor<half> weight_half_reg3;
        MicroAPI::RegTensor<half> weight_half_reg4;
        MicroAPI::RegTensor<half> weight_packed_reg1;
        MicroAPI::RegTensor<half> weight_packed_reg2;
        MicroAPI::RegTensor<half> weight_pack_dummy1;
        MicroAPI::RegTensor<half> weight_pack_dummy2;
        MicroAPI::RegTensor<half> weight_reg1;
        MicroAPI::RegTensor<half> weight_reg2;
        MicroAPI::RegTensor<half> alpha_pair[2];
        MicroAPI::RegTensor<half> alpha_pair2[2];
        MicroAPI::UnalignRegForStore _unalignreg_0;
        __ubuf__ half* _cursor_522 = alpha_max_out + alpha_max_start_pos;
        MicroAPI::Duplicate(alpha_pair[0], (half)-999.0f, _tmp_maskreg_1);
        MicroAPI::Duplicate(alpha_pair[1], (half)-999.0f, _tmp_maskreg_1);
        MicroAPI::Duplicate(alpha_pair2[0], (half)-999.0f, _tmp_maskreg_1);
        MicroAPI::Duplicate(alpha_pair2[1], (half)-999.0f, _tmp_maskreg_1);
        MicroAPI::Duplicate(alpha_compare_reg, (bfloat16_t)0.0f, _tmp_maskreg_2);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(weight_float_reg1, weight_ub);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(weight_float_reg2, weight_ub + 64);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(weight_float_reg3, weight_ub + 128);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(weight_float_reg4, weight_ub + 192);
        MicroAPI::Cast<half, float, stage4_compute_d_alpha0_vf_default_castcfg>(weight_half_reg1, weight_float_reg1, _tmp_maskreg_1);
        MicroAPI::Cast<half, float, stage4_compute_d_alpha0_vf_default_castcfg>(weight_half_reg2, weight_float_reg2, _tmp_maskreg_1);
        MicroAPI::Cast<half, float, stage4_compute_d_alpha0_vf_default_castcfg>(weight_half_reg3, weight_float_reg3, _tmp_maskreg_1);
        MicroAPI::Cast<half, float, stage4_compute_d_alpha0_vf_default_castcfg>(weight_half_reg4, weight_float_reg4, _tmp_maskreg_1);
        MicroAPI::DeInterleave(weight_packed_reg1, weight_pack_dummy1, weight_half_reg1, weight_half_reg2);
        MicroAPI::DeInterleave(weight_packed_reg2, weight_pack_dummy2, weight_half_reg3, weight_half_reg4);
        MicroAPI::Copy(weight_reg1, weight_packed_reg1, _tmp_maskreg_1);
        MicroAPI::Copy(weight_reg2, weight_packed_reg2, _tmp_maskreg_1);
        for (uint16_t i = (uint16_t)0; i < (uint16_t)cal_pixel*valid_gs_num; i += (uint16_t)512) {
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(alpha1_reg, alpha1_ub + i);
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(d_alpha1_reg, d_alpha1_ub + i);
            MicroAPI::Duplicate(d_alpha0_reg, (bfloat16_t)0.0f, _tmp_maskreg_2);
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(alpha1_reg2, alpha1_ub + (i + 128));
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(d_alpha1_reg2, d_alpha1_ub + (i + 128));
            MicroAPI::Duplicate(d_alpha0_reg2, (bfloat16_t)0.0f, _tmp_maskreg_2);
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(alpha1_reg3, alpha1_ub + (i + 256));
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(d_alpha1_reg3, d_alpha1_ub + (i + 256));
            MicroAPI::Duplicate(d_alpha0_reg3, (bfloat16_t)0.0f, _tmp_maskreg_2);
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(alpha1_reg4, alpha1_ub + (i + 384));
            MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_NORM>(d_alpha1_reg4, d_alpha1_ub + (i + 384));
            MicroAPI::Duplicate(d_alpha0_reg4, (bfloat16_t)0.0f, _tmp_maskreg_2);
            MicroAPI::Cast<half, bfloat16_t, stage4_compute_d_alpha0_vf_default_castcfg>(alpha1_reg_half, alpha1_reg, _tmp_maskreg_1);
            MicroAPI::Cast<half, bfloat16_t, stage4_compute_d_alpha0_vf_default_castcfg>(alpha1_reg_half2, alpha1_reg2, _tmp_maskreg_1);
            MicroAPI::Cast<half, bfloat16_t, stage4_compute_d_alpha0_vf_default_castcfg>(alpha1_reg_half3, alpha1_reg3, _tmp_maskreg_1);
            MicroAPI::Cast<half, bfloat16_t, stage4_compute_d_alpha0_vf_default_castcfg>(alpha1_reg_half4, alpha1_reg4, _tmp_maskreg_1);
            MicroAPI::Div(alpha1_reg_half, alpha1_reg_half, weight_reg1, _tmp_maskreg_1);
            MicroAPI::Div(alpha1_reg_half2, alpha1_reg_half2, weight_reg2, _tmp_maskreg_1);
            MicroAPI::Div(alpha1_reg_half3, alpha1_reg_half3, weight_reg1, _tmp_maskreg_1);
            MicroAPI::Div(alpha1_reg_half4, alpha1_reg_half4, weight_reg2, _tmp_maskreg_1);
            MicroAPI::ReduceMax(alpha_pair[0], alpha1_reg_half, _tmp_maskreg_1);
            MicroAPI::ReduceMax(alpha_pair[1], alpha1_reg_half2, _tmp_maskreg_1);
            MicroAPI::ReduceMax(alpha_pair2[0], alpha1_reg_half3, _tmp_maskreg_1);
            MicroAPI::ReduceMax(alpha_pair2[1], alpha1_reg_half4, _tmp_maskreg_1);
            MicroAPI::Max(alpha_pair[0], alpha_pair[0], alpha_pair[1], _tmp_maskreg_1);
            MicroAPI::Max(alpha_pair2[0], alpha_pair2[0], alpha_pair2[1], _tmp_maskreg_1);
            MicroAPI::Compare<bfloat16_t, CMPMODE::GT>(mask, alpha1_reg, alpha_compare_reg, _tmp_maskreg_2);
            MicroAPI::Compare<bfloat16_t, CMPMODE::GT>(mask2, alpha1_reg2, alpha_compare_reg, _tmp_maskreg_2);
            MicroAPI::Compare<bfloat16_t, CMPMODE::GT>(mask3, alpha1_reg3, alpha_compare_reg, _tmp_maskreg_2);
            MicroAPI::Compare<bfloat16_t, CMPMODE::GT>(mask4, alpha1_reg4, alpha_compare_reg, _tmp_maskreg_2);
            MicroAPI::Copy(d_alpha0_reg, d_alpha1_reg, mask);
            MicroAPI::Copy(d_alpha0_reg2, d_alpha1_reg2, mask2);
            MicroAPI::Copy(d_alpha0_reg3, d_alpha1_reg3, mask3);
            MicroAPI::Copy(d_alpha0_reg4, d_alpha1_reg4, mask4);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_NORM_B16>(d_alpha0_out + i, d_alpha0_reg, _tmp_maskreg_2);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_NORM_B16>(d_alpha0_out + (i + 128), d_alpha0_reg2, _tmp_maskreg_2);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_NORM_B16>(d_alpha0_out + (i + 256), d_alpha0_reg3, _tmp_maskreg_2);
            MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_NORM_B16>(d_alpha0_out + (i + 384), d_alpha0_reg4, _tmp_maskreg_2);
            MicroAPI::StoreUnAlign<half, MicroAPI::PostLiteral::POST_MODE_UPDATE>(_cursor_522, alpha_pair[0], _unalignreg_0, 1);
            MicroAPI::StoreUnAlign<half, MicroAPI::PostLiteral::POST_MODE_UPDATE>(_cursor_522, alpha_pair2[0], _unalignreg_0, 1);
        }
        MicroAPI::StoreUnAlignPost<half, MicroAPI::PostLiteral::POST_MODE_UPDATE>(_cursor_522, _unalignreg_0, 0);
    }   
}

