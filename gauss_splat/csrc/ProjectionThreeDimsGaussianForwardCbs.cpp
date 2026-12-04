/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include <string>
#include "functions.h"
#include "OpApiCommon.h"

namespace {
    constexpr int32_t PINHOLE_TYPE = 0;
    constexpr int32_t ORTHO_TYPE = 1;
    constexpr int32_t FISHEYE_TYPE = 2;
}

using namespace NPU_NAME_SPACE;
using namespace std;

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> projection_three_dims_gaussian_forward_cbs(
    at::Tensor& means, at::Tensor& covars, at::Tensor& opacities,
    at::Tensor& viewmats, at::Tensor& ks,
    at::Tensor& quat, at::Tensor& scales,
    int32_t width, int32_t height, double eps,
    bool calc_compensations, std::string camera_model, bool is_arch35,
    at::Tensor& means2d, at::Tensor& depths, at::Tensor& conics,
    at::Tensor& compensations, at::Tensor& det, at::Tensor& radius, at::Tensor& covars2d)
{
    TORCH_CHECK(means.scalar_type() == at::kFloat,
        "means: float32 tensor expected but got a tensor with dtype: ", means.scalar_type());
    TORCH_CHECK(viewmats.scalar_type() == at::kFloat,
        "viewmats: float32 tensor expected but got a tensor with dtype: ", viewmats.scalar_type());
    TORCH_CHECK(ks.scalar_type() == at::kFloat,
        "ks: float32 tensor expected but got a tensor with dtype: ", ks.scalar_type());
    if (covars.defined() && covars.numel() > 0) {
        TORCH_CHECK(covars.scalar_type() == at::kFloat,
            "covars: float32 tensor expected but got a tensor with dtype: ", covars.scalar_type());
    }
    if (quat.defined() && quat.numel() > 0) {
        TORCH_CHECK(quat.scalar_type() == at::kFloat,
            "quat: float32 tensor expected but got a tensor with dtype: ", quat.scalar_type());
        TORCH_CHECK(scales.defined() && scales.numel() > 0 && scales.scalar_type() == at::kFloat,
            "scales: float32 tensor required together with quats");
    }
    
    int32_t cameraType;
    std::string upperCameraModel = camera_model;
    std::transform(upperCameraModel.begin(), upperCameraModel.end(), upperCameraModel.begin(), ::toupper);

    if (upperCameraModel == "PINHOLE") {
        cameraType = PINHOLE_TYPE;
    } else if (upperCameraModel == "ORTHO") {
        cameraType = ORTHO_TYPE;
    } else if (upperCameraModel == "FISHEYE") {
        cameraType = FISHEYE_TYPE;
    } else {
        AT_ERROR("Unsupported camera model: ", camera_model, ". Supported models: PINHOLE, ORTHO, FISHEYE");
    }

    auto batchSize = means.sizes()[0];
    auto gaussianNum = means.sizes()[2];
    auto cameraNum = viewmats.sizes()[1];

    at::Tensor _covars = (covars.defined() && covars.numel() > 0) ? covars : at::Tensor();
    at::Tensor _quat   = (quat.defined()   && quat.numel()   > 0) ? quat   : at::Tensor();
    at::Tensor _scales = (scales.defined() && scales.numel() > 0) ? scales : at::Tensor();
    if (is_arch35) {
        EXEC_NPU_CMD(aclnnProjectionThreeDimsGaussianForward, means, _covars, viewmats, ks,
                     _quat, _scales, width, height, eps, calc_compensations, cameraType,
                     means2d, depths, conics, compensations, det, radius, covars2d);
    } else {
        EXEC_NPU_CMD(aclnnProjectionThreeDimsGaussianForward, means, _covars, viewmats, ks,
                     width, height, eps, calc_compensations, cameraType,
                     means2d, depths, conics, compensations, det, radius, covars2d);
    }
    
    return std::tie(means2d, depths, conics, compensations, det, radius, covars2d);
}
