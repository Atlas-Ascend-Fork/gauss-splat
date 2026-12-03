/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_flash_gaussian_build_mask.h"
#include "test_utils.h"

using namespace std;

namespace {

// The tiling derives numTile = ceil(H / tile_size) * ceil(W / tile_size) from the
// attrs and rejects any tile_grid / output shape that does not match it.
constexpr int64_t kImageWidth = 800;
constexpr int64_t kImageHeight = 600;
constexpr int64_t kTileSize = 16;
constexpr int64_t kNumTile = ((kImageHeight + kTileSize - 1) / kTileSize) * ((kImageWidth + kTileSize - 1) / kTileSize);

struct TensorResources {
    void *means2dDeviceAddr = nullptr;
    void *opacityDeviceAddr = nullptr;
    void *conicsDeviceAddr = nullptr;
    void *covars2dDeviceAddr = nullptr;
    void *depthsDeviceAddr = nullptr;
    void *cntDeviceAddr = nullptr;
    void *tileGridDeviceAddr = nullptr;
    void *gatherMaskDeviceAddr = nullptr;
    void *tileSumDeviceAddr = nullptr;
    void *tileDepthsDeviceAddr = nullptr;
    void *gaussIndexDeviceAddr = nullptr;

    aclTensor *means2dTensor = nullptr;
    aclTensor *opacityTensor = nullptr;
    aclTensor *conicsTensor = nullptr;
    aclTensor *covars2dTensor = nullptr;
    aclTensor *depthsTensor = nullptr;
    aclTensor *cntTensor = nullptr;
    aclTensor *tileGridTensor = nullptr;
    aclTensor *gatherMaskTensor = nullptr;
    aclTensor *tileSumTensor = nullptr;
    aclTensor *tileDepthsTensor = nullptr;
    aclTensor *gaussIndexTensor = nullptr;
};

int InitializeTensors(TensorResources &resources)
{
    int64_t batchSize = 1;
    int64_t cameraNum = 1;
    int64_t gaussNum = 256;
    int64_t numTile = kNumTile;
    // gather_mask has one scratch row per active AIV core; query the real core count.
    int64_t coreNum = 0;
    const aclError infoRet = aclrtGetDeviceInfo(0, ACL_DEV_ATTR_VECTOR_CORE_NUM, &coreNum);
    const int64_t blockNum = (infoRet == ACL_SUCCESS && coreNum > 0) ? coreNum : 64;

    std::vector<int64_t> means2dShape = {batchSize, cameraNum, 2, gaussNum};
    std::vector<int64_t> opacityShape = {batchSize, cameraNum, 1, gaussNum};
    std::vector<int64_t> conicsShape = {batchSize, cameraNum, 3, gaussNum};
    std::vector<int64_t> covars2dShape = {batchSize, cameraNum, 3, gaussNum};
    // depths must be rank 4: (B, C, 1, N)
    std::vector<int64_t> depthsShape = {batchSize, cameraNum, 1, gaussNum};
    std::vector<int64_t> cntShape = {batchSize, cameraNum, 1};
    std::vector<int64_t> tileGridShape = {numTile, 2};
    std::vector<int64_t> gatherMaskShape = {blockNum, 20, gaussNum};
    std::vector<int64_t> tileSumShape = {1, 1, numTile, 1};
    std::vector<int64_t> tileDepthsShape = {batchSize, cameraNum, numTile, gaussNum};
    std::vector<int64_t> gaussIndexShape = {batchSize, cameraNum, numTile, gaussNum};

    std::vector<float> means2dHostData(GetShapeSize(means2dShape), 100.0f);
    std::vector<float> opacityHostData(GetShapeSize(opacityShape), 0.5f);
    std::vector<float> conicsHostData(GetShapeSize(conicsShape), 0.0f);
    std::vector<float> covars2dHostData(GetShapeSize(covars2dShape), 0.0f);
    std::vector<float> depthsHostData(GetShapeSize(depthsShape), 5.0f);
    std::vector<int32_t> cntHostData(GetShapeSize(cntShape), 100);
    std::vector<float> tileGridHostData(GetShapeSize(tileGridShape), 0.0f);
    std::vector<float> gatherMaskHostData(GetShapeSize(gatherMaskShape), 1.0f);
    std::vector<int32_t> tileSumHostData(GetShapeSize(tileSumShape), 0);
    std::vector<float> tileDepthsHostData(GetShapeSize(tileDepthsShape), 0.0f);
    std::vector<float> gaussIndexHostData(GetShapeSize(gaussIndexShape), 0.0f);

    int ret = CreateAclTensor(means2dHostData, means2dShape, &resources.means2dDeviceAddr, aclDataType::ACL_FLOAT,
                              &resources.means2dTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(opacityHostData, opacityShape, &resources.opacityDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.opacityTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(conicsHostData, conicsShape, &resources.conicsDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.conicsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(covars2dHostData, covars2dShape, &resources.covars2dDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.covars2dTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(depthsHostData, depthsShape, &resources.depthsDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.depthsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret =
        CreateAclTensor(cntHostData, cntShape, &resources.cntDeviceAddr, aclDataType::ACL_INT32, &resources.cntTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(tileGridHostData, tileGridShape, &resources.tileGridDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.tileGridTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(gatherMaskHostData, gatherMaskShape, &resources.gatherMaskDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.gatherMaskTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(tileSumHostData, tileSumShape, &resources.tileSumDeviceAddr, aclDataType::ACL_INT32,
                          &resources.tileSumTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(tileDepthsHostData, tileDepthsShape, &resources.tileDepthsDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.tileDepthsTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = CreateAclTensor(gaussIndexHostData, gaussIndexShape, &resources.gaussIndexDeviceAddr, aclDataType::ACL_FLOAT,
                          &resources.gaussIndexTensor);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    return ACL_SUCCESS;
}

int ExecuteFlashGaussianBuildMask(TensorResources &resources, aclrtStream stream, void **workspaceAddr,
                                  uint64_t *workspaceSize)
{
    float imageWidth = static_cast<float>(kImageWidth);
    float imageHeight = static_cast<float>(kImageHeight);
    int64_t tileSize = kTileSize;
    double bboxMult = 1.0;
    aclOpExecutor *executor;

    int ret = aclnnFlashGaussianBuildMaskGetWorkspaceSize(
        resources.means2dTensor, resources.opacityTensor, resources.conicsTensor, resources.covars2dTensor,
        resources.depthsTensor, resources.cntTensor, resources.tileGridTensor, resources.gatherMaskTensor, imageWidth,
        imageHeight, tileSize, bboxMult, resources.tileSumTensor, resources.tileDepthsTensor,
        resources.gaussIndexTensor, workspaceSize, &executor);

    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnFlashGaussianBuildMaskGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }

    if (*workspaceSize > 0ULL) {
        ret = aclrtMalloc(workspaceAddr, *workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!CHECK_RET(ret == ACL_SUCCESS))
            return ret;
    }

    ret = aclnnFlashGaussianBuildMask(*workspaceAddr, *workspaceSize, executor, stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnFlashGaussianBuildMask failed. ERROR: %d\n", ret);
        return ret;
    }

    return ACL_SUCCESS;
}

void DestroyAclTensorIfPresent(aclTensor *tensor)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
}

void FreeDeviceAddrIfPresent(void *addr)
{
    if (addr != nullptr) {
        aclrtFree(addr);
    }
}

void CleanupResources(TensorResources &resources, void *workspaceAddr, aclrtStream stream, int32_t deviceId)
{
    DestroyAclTensorIfPresent(resources.means2dTensor);
    DestroyAclTensorIfPresent(resources.opacityTensor);
    DestroyAclTensorIfPresent(resources.conicsTensor);
    DestroyAclTensorIfPresent(resources.covars2dTensor);
    DestroyAclTensorIfPresent(resources.depthsTensor);
    DestroyAclTensorIfPresent(resources.cntTensor);
    DestroyAclTensorIfPresent(resources.tileGridTensor);
    DestroyAclTensorIfPresent(resources.gatherMaskTensor);
    DestroyAclTensorIfPresent(resources.tileSumTensor);
    DestroyAclTensorIfPresent(resources.tileDepthsTensor);
    DestroyAclTensorIfPresent(resources.gaussIndexTensor);

    FreeDeviceAddrIfPresent(resources.means2dDeviceAddr);
    FreeDeviceAddrIfPresent(resources.opacityDeviceAddr);
    FreeDeviceAddrIfPresent(resources.conicsDeviceAddr);
    FreeDeviceAddrIfPresent(resources.covars2dDeviceAddr);
    FreeDeviceAddrIfPresent(resources.depthsDeviceAddr);
    FreeDeviceAddrIfPresent(resources.cntDeviceAddr);
    FreeDeviceAddrIfPresent(resources.tileGridDeviceAddr);
    FreeDeviceAddrIfPresent(resources.gatherMaskDeviceAddr);
    FreeDeviceAddrIfPresent(resources.tileSumDeviceAddr);
    FreeDeviceAddrIfPresent(resources.tileDepthsDeviceAddr);
    FreeDeviceAddrIfPresent(resources.gaussIndexDeviceAddr);

    FreeDeviceAddrIfPresent(workspaceAddr);
    if (stream)
        aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

} // namespace

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    TensorResources resources = {};
    void *workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    std::vector<int64_t> tileSumShape = {kNumTile};
    int ret = ACL_SUCCESS;

    ret = Init(deviceId, &stream);
    if (!CHECK_RET(ret == ACL_SUCCESS))
        return ret;

    ret = InitializeTensors(resources);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    ret = ExecuteFlashGaussianBuildMask(resources, stream, &workspaceAddr, &workspaceSize);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        CleanupResources(resources, workspaceAddr, stream, deviceId);
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    if (!CHECK_RET(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
    }

    PrintIntResult(tileSumShape, &resources.tileSumDeviceAddr, "tileSum");

    CleanupResources(resources, workspaceAddr, stream, deviceId);
    return 0;
}