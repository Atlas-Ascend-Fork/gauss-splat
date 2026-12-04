#pragma once
#include "tensorutils.h"

__aicore__ inline void _build_camera_mean_intrinsic_grad_vf(__ubuf__ float* mean_x_ub, __ubuf__ float* mean_y_ub, __ubuf__ float* mean_z_ub, __ubuf__ float* vmean_x_ub, __ubuf__ float* vmean_y_ub, __ubuf__ float* proj_covar_ub, __ubuf__ float* camera_vmean_ub, __ubuf__ float* camera_grad_ub){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_1 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> _tmp_reg_3;
        MicroAPI::RegTensor<float> _tmp_reg_2;
        MicroAPI::RegTensor<float> _tmp_reg_0;
        MicroAPI::RegTensor<float> mx;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(mx, mean_x_ub);
        MicroAPI::RegTensor<float> my;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(my, mean_y_ub);
        MicroAPI::RegTensor<float> mz;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(mz, mean_z_ub);
        MicroAPI::RegTensor<float> vx;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vx, camera_vmean_ub);
        MicroAPI::RegTensor<float> vy;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vy, camera_vmean_ub + 1 * 64);
        MicroAPI::RegTensor<float> vz;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vz, camera_vmean_ub + 2 * 64);
        MicroAPI::Mul(_tmp_reg_0, vx, mx, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vx, my, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 1 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vx, mz, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 2 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vy, mx, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 3 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vy, my, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 4 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vy, mz, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 5 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vz, mx, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 6 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vz, my, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 7 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, vz, mz, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 8 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 9 * 64, vx, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 10 * 64, vy, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 11 * 64, vz, _tmp_maskreg_1);
        MicroAPI::RegTensor<float> vmx;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vmx, vmean_x_ub);
        MicroAPI::RegTensor<float> vmy;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vmy, vmean_y_ub);
        MicroAPI::RegTensor<float> inv_z;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(inv_z, proj_covar_ub + 10 * 64);
        MicroAPI::RegTensor<float> norm_x;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(norm_x, proj_covar_ub + 13 * 64);
        MicroAPI::RegTensor<float> norm_y;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(norm_y, proj_covar_ub + 14 * 64);
        MicroAPI::RegTensor<float> clamp_x;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(clamp_x, proj_covar_ub + 7 * 64);
        MicroAPI::Mul(clamp_x, clamp_x, inv_z, _tmp_maskreg_1);
        MicroAPI::RegTensor<float> clamp_y;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(clamp_y, proj_covar_ub + 8 * 64);
        MicroAPI::Mul(clamp_y, clamp_y, inv_z, _tmp_maskreg_1);
        MicroAPI::RegTensor<float> vj00;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vj00, proj_covar_ub + 15 * 64);
        MicroAPI::RegTensor<float> vj11;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vj11, proj_covar_ub + 16 * 64);
        MicroAPI::RegTensor<float> vj02;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vj02, proj_covar_ub + 17 * 64);
        MicroAPI::RegTensor<float> vj12;
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(vj12, proj_covar_ub + 18 * 64);
        MicroAPI::Mul(_tmp_reg_0, norm_x, vmx, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_2, inv_z, vj00, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_3, inv_z, clamp_x, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, _tmp_reg_0, _tmp_reg_2, _tmp_maskreg_1);
        MicroAPI::Add(_tmp_reg_2, _tmp_reg_3, vj02, _tmp_maskreg_1);
        MicroAPI::Sub(_tmp_reg_0, _tmp_reg_0, _tmp_reg_2, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 12 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_0, norm_y, vmy, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_2, inv_z, vj11, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_3, inv_z, clamp_y, _tmp_maskreg_1);
        MicroAPI::Add(_tmp_reg_0, _tmp_reg_0, _tmp_reg_2, _tmp_maskreg_1);
        MicroAPI::Mul(_tmp_reg_2, _tmp_reg_3, vj12, _tmp_maskreg_1);
        MicroAPI::Sub(_tmp_reg_0, _tmp_reg_0, _tmp_reg_2, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 13 * 64, _tmp_reg_0, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 14 * 64, vmx, _tmp_maskreg_1);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 15 * 64, vmy, _tmp_maskreg_1);
    }
}
