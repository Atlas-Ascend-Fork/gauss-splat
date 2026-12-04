#pragma once
#include "tensorutils.h"

__aicore__ inline void _reduce_camera_grad_vf(__ubuf__ float* camera_grad_ub){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> rows[16];
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[0], camera_grad_ub);
        MicroAPI::ReduceSum(rows[0], rows[0], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub, rows[0], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[1], camera_grad_ub + 1 * 64);
        MicroAPI::ReduceSum(rows[1], rows[1], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 1 * 64, rows[1], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[2], camera_grad_ub + 2 * 64);
        MicroAPI::ReduceSum(rows[2], rows[2], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 2 * 64, rows[2], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[3], camera_grad_ub + 3 * 64);
        MicroAPI::ReduceSum(rows[3], rows[3], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 3 * 64, rows[3], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[4], camera_grad_ub + 4 * 64);
        MicroAPI::ReduceSum(rows[4], rows[4], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 4 * 64, rows[4], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[5], camera_grad_ub + 5 * 64);
        MicroAPI::ReduceSum(rows[5], rows[5], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 5 * 64, rows[5], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[6], camera_grad_ub + 6 * 64);
        MicroAPI::ReduceSum(rows[6], rows[6], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 6 * 64, rows[6], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[7], camera_grad_ub + 7 * 64);
        MicroAPI::ReduceSum(rows[7], rows[7], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 7 * 64, rows[7], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[8], camera_grad_ub + 8 * 64);
        MicroAPI::ReduceSum(rows[8], rows[8], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 8 * 64, rows[8], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[9], camera_grad_ub + 9 * 64);
        MicroAPI::ReduceSum(rows[9], rows[9], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 9 * 64, rows[9], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[10], camera_grad_ub + 10 * 64);
        MicroAPI::ReduceSum(rows[10], rows[10], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 10 * 64, rows[10], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[11], camera_grad_ub + 11 * 64);
        MicroAPI::ReduceSum(rows[11], rows[11], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 11 * 64, rows[11], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[12], camera_grad_ub + 12 * 64);
        MicroAPI::ReduceSum(rows[12], rows[12], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 12 * 64, rows[12], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[13], camera_grad_ub + 13 * 64);
        MicroAPI::ReduceSum(rows[13], rows[13], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 13 * 64, rows[13], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[14], camera_grad_ub + 14 * 64);
        MicroAPI::ReduceSum(rows[14], rows[14], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 14 * 64, rows[14], _tmp_maskreg_0);
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(rows[15], camera_grad_ub + 15 * 64);
        MicroAPI::ReduceSum(rows[15], rows[15], _tmp_maskreg_0);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(camera_grad_ub + 15 * 64, rows[15], _tmp_maskreg_0);
    }
}
