#pragma once
#include "tensorutils.h"

__aicore__ inline void normalize_render_ub_vf(__ubuf__ float* render_ub, __ubuf__ float* norm_render_ub, const int &cal_pixel, const int &color_dims){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> render_regs[8];
        MicroAPI::RegTensor<float> denom_reg;
        for (uint16_t i = (uint16_t)0; i < (uint16_t)Align16B(cal_pixel); i += (uint16_t)64) {
            if ((color_dims + 1) > 7) {
                MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(denom_reg, render_ub + 8 * cal_pixel + i);
            } else {
                if ((color_dims + 1) > 6) {
                    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(denom_reg, render_ub + 7 * cal_pixel + i);
                } else {
                    if ((color_dims + 1) > 5) {
                        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(denom_reg, render_ub + 6 * cal_pixel + i);
                    } else {
                        if ((color_dims + 1) > 4) {
                            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(denom_reg, render_ub + 5 * cal_pixel + i);
                        } else {
                            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(denom_reg, render_ub + 4 * cal_pixel + i);
                        }
                    }
                }
            }
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[0], render_ub + i);
            MicroAPI::Div(render_regs[0], render_regs[0], denom_reg, _tmp_maskreg_0);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + i, render_regs[0], _tmp_maskreg_0);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[1], render_ub + 1 * cal_pixel + i);
            MicroAPI::Div(render_regs[1], render_regs[1], denom_reg, _tmp_maskreg_0);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + 1 * cal_pixel + i, render_regs[1], _tmp_maskreg_0);
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[2], render_ub + 2 * cal_pixel + i);
            MicroAPI::Div(render_regs[2], render_regs[2], denom_reg, _tmp_maskreg_0);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + 2 * cal_pixel + i, render_regs[2], _tmp_maskreg_0);
            if ((color_dims + 1) > 3) {
                MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[3], render_ub + 3 * cal_pixel + i);
                MicroAPI::Div(render_regs[3], render_regs[3], denom_reg, _tmp_maskreg_0);
                MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + 3 * cal_pixel + i, render_regs[3], _tmp_maskreg_0);
                if ((color_dims + 1) > 4) {
                    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[4], render_ub + 4 * cal_pixel + i);
                    MicroAPI::Div(render_regs[4], render_regs[4], denom_reg, _tmp_maskreg_0);
                    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + 4 * cal_pixel + i, render_regs[4], _tmp_maskreg_0);
                    if ((color_dims + 1) > 5) {
                        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[5], render_ub + 5 * cal_pixel + i);
                        MicroAPI::Div(render_regs[5], render_regs[5], denom_reg, _tmp_maskreg_0);
                        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + 5 * cal_pixel + i, render_regs[5], _tmp_maskreg_0);
                        if ((color_dims + 1) > 6) {
                            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[6], render_ub + 6 * cal_pixel + i);
                            MicroAPI::Div(render_regs[6], render_regs[6], denom_reg, _tmp_maskreg_0);
                            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + 6 * cal_pixel + i, render_regs[6], _tmp_maskreg_0);
                            if ((color_dims + 1) > 7) {
                                MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(render_regs[7], render_ub + 7 * cal_pixel + i);
                                MicroAPI::Div(render_regs[7], render_regs[7], denom_reg, _tmp_maskreg_0);
                                MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(norm_render_ub + 7 * cal_pixel + i, render_regs[7], _tmp_maskreg_0);
                            }
                        }
                    }
                }
            }
        }
    }
}
