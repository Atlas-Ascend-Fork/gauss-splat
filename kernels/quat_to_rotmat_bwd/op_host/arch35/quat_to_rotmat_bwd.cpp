/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "quat_to_rotmat_bwd_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
const uint32_t QUAT_PTR_INDEX = 0;
const uint32_t V_ROTMAT_PTR_INDEX = 1;
const uint32_t V_QUAT_PTR_INDEX = 0;

const uint32_t BATCH_SIZE_INDEX = 0;
const uint32_t QUAT_CHANNEL_INDEX = 1;
const uint32_t GAUSSIAN_NUM_INDEX = 2;
const uint32_t QUAT_RANK = 3;
const uint32_t QUAT_CHANNEL_NUM = 4;
const uint32_t ROTMAT_ROW_INDEX = 1;
const uint32_t ROTMAT_COL_INDEX = 2;
const uint32_t V_ROTMAT_GAUSSIAN_NUM_INDEX = 3;
const uint32_t ROTMAT_RANK = 4;
const uint32_t ROTMAT_ROW_NUM = 3;
const uint32_t ROTMAT_COL_NUM = 3;

// ALIGN_VALUE is 64 (DESIGN.md §3.4(3)): the MicroAPI register-resident path needs the 64-lane block / 256 B plane alignment.
const uint32_t ALIGN_VALUE = 64;
const int32_t FLOAT_SIZE = 4;
// UB budget ratio 0.8 expressed as an exact integer fraction to avoid floating-point tiling math.
const int64_t UB_RATIO_NUM = 4;
const int64_t UB_RATIO_DEN = 5;

// BN_NUM = floats per task counted in UB, double buffer already included (DESIGN.md §3.4(2)).
const uint32_t BN_NUM = 34;  // (4 + 9 in + 4 out) * DB(2), no temp planes
// UB-derived tile limit (1472 on 248 KB UB, 78.8% UB).
const int32_t TASK_NUM_PER_LOOP_CAP = 2048;
// Minimum tiles per core when the adaptive tile size is chosen (keeps CopyIn/Compute/CopyOut overlap).
const uint32_t MIN_TILES_PER_CORE = 4;

// TilingKey is always 1 (MicroAPI register-resident).
const int32_t DEFAULT_TILING_KEY = 1;
}  // namespace

namespace optiling {
static ge::graphStatus TilingForQuatToRotmatBwd(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto quatTensorPtr = context->GetInputTensor(QUAT_PTR_INDEX);
    auto vRotmatTensorPtr = context->GetInputTensor(V_ROTMAT_PTR_INDEX);
    auto quatShape = context->GetInputShape(QUAT_PTR_INDEX);
    auto vRotmatShape = context->GetInputShape(V_ROTMAT_PTR_INDEX);
    auto vQuatShape = context->GetOutputShape(V_QUAT_PTR_INDEX);
    if (quatTensorPtr == nullptr || vRotmatTensorPtr == nullptr || quatShape == nullptr ||
        vRotmatShape == nullptr || vQuatShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // spec_bwd.yaml shape_constraints: quat.shape == [B, 4, N], v_rotmat.shape == [B, 3, 3, N] with the same
    // B / N (no broadcasting), B >= 1, N >= 1, B*N <= 2^31 - 1.
    const gert::Shape& quatStorageShape = quatShape->GetStorageShape();
    if (quatStorageShape.GetDimNum() != QUAT_RANK ||
        quatStorageShape.GetDim(QUAT_CHANNEL_INDEX) != QUAT_CHANNEL_NUM) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& vRotmatStorageShape = vRotmatShape->GetStorageShape();
    if (vRotmatStorageShape.GetDimNum() != ROTMAT_RANK ||
        vRotmatStorageShape.GetDim(ROTMAT_ROW_INDEX) != ROTMAT_ROW_NUM ||
        vRotmatStorageShape.GetDim(ROTMAT_COL_INDEX) != ROTMAT_COL_NUM) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batchSizeNum = quatStorageShape.GetDim(BATCH_SIZE_INDEX);
    const int64_t gaussianNum = quatStorageShape.GetDim(GAUSSIAN_NUM_INDEX);
    if (batchSizeNum < 1 || gaussianNum < 1) {
        return ge::GRAPH_FAILED;
    }
    if (vRotmatStorageShape.GetDim(BATCH_SIZE_INDEX) != batchSizeNum ||
        vRotmatStorageShape.GetDim(V_ROTMAT_GAUSSIAN_NUM_INDEX) != gaussianNum) {
        return ge::GRAPH_FAILED;
    }
    if (batchSizeNum > INT32_MAX / gaussianNum) {
        return ge::GRAPH_FAILED;
    }

    // v_quat.shape == [B, 4, N]: the aclnn layer does not compare the caller's output descriptor with the
    // inferred shape, so a mismatched descriptor is rejected here before the kernel writes B * 4 * N elements.
    const gert::Shape& vQuatStorageShape = vQuatShape->GetStorageShape();
    if (vQuatStorageShape.GetDimNum() != QUAT_RANK ||
        vQuatStorageShape.GetDim(BATCH_SIZE_INDEX) != batchSizeNum ||
        vQuatStorageShape.GetDim(QUAT_CHANNEL_INDEX) != QUAT_CHANNEL_NUM ||
        vQuatStorageShape.GetDim(GAUSSIAN_NUM_INDEX) != gaussianNum) {
        return ge::GRAPH_FAILED;
    }

    auto platform = context->GetPlatformInfo();
    if (platform == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = platform_ascendc::PlatformAscendC(platform);
    uint64_t ubTotalSize = 0;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubTotalSize);
    uint32_t blockDim = platformInfo.GetCoreNumAiv();
    if (blockDim == 0 || ubTotalSize == 0) {
        return ge::GRAPH_FAILED;
    }

    // Block-level flattening over B * ceil(N / 64): one task = one 64-lane block, batches are
    // concatenated at block granularity so the core split balances the whole (B, N) domain and no
    // per-batch tail tile is produced (DESIGN.md §3.4(2)).
    const uint32_t N = static_cast<uint32_t>(gaussianNum);
    const uint32_t B = static_cast<uint32_t>(batchSizeNum);
    const uint32_t blocksPerBatch = (N + ALIGN_VALUE - 1) / ALIGN_VALUE;
    const uint32_t totalTaskNum = B * blocksPerBatch;  // <= B * N <= INT32_MAX
    uint32_t taskNumPerScore = totalTaskNum / blockDim;
    uint32_t taskNumPerLcore = taskNumPerScore + 1;
    uint32_t numScore = blockDim * taskNumPerLcore - totalTaskNum;
    uint32_t numLcore = blockDim - numScore;
    if (taskNumPerScore == 0) {
        blockDim = blockDim - numScore;
    }

    // T_max = min(align_down(floor(UB * 0.8 / (BN_NUM * 4)), 64), cap); BN_NUM already includes DB.
    int64_t tMax = static_cast<int64_t>(ubTotalSize) * UB_RATIO_NUM /
                   (UB_RATIO_DEN * static_cast<int64_t>(BN_NUM) * FLOAT_SIZE);
    tMax = (tMax / static_cast<int64_t>(ALIGN_VALUE)) * static_cast<int64_t>(ALIGN_VALUE);
    if (tMax > TASK_NUM_PER_LOOP_CAP) {
        tMax = TASK_NUM_PER_LOOP_CAP;
    }
    if (tMax <= 0) {
        return ge::GRAPH_FAILED;
    }

    // Adaptive T (samples): spread the heaviest core's blocks over >= MIN_TILES_PER_CORE tiles
    // with balanced tile sizes, so every tile is as full as possible and no tiny tail tile appears.
    const uint32_t maxBlocksPerCore = (numLcore > 0) ? taskNumPerLcore : taskNumPerScore;
    const uint32_t tMaxBlocks = static_cast<uint32_t>(tMax) / ALIGN_VALUE;
    uint32_t loops = (maxBlocksPerCore + tMaxBlocks - 1) / tMaxBlocks;
    if (loops < MIN_TILES_PER_CORE) {
        loops = MIN_TILES_PER_CORE;
    }
    uint32_t tBlocks = (maxBlocksPerCore + loops - 1) / loops;
    if (tBlocks < 1) {
        tBlocks = 1;
    }
    if (tBlocks > tMaxBlocks) {
        tBlocks = tMaxBlocks;
    }
    int32_t taskNumPerLoop = static_cast<int32_t>(tBlocks * ALIGN_VALUE);

    QuatToRotmatBwdTilingData tiling;
    tiling.set_batchSizeNum(static_cast<uint32_t>(batchSizeNum));
    tiling.set_gaussianNum(N);
    tiling.set_taskNumPerScore(taskNumPerScore);
    tiling.set_taskNumPerLcore(taskNumPerLcore);
    tiling.set_numLcore(numLcore);
    tiling.set_taskNumPerLoop(taskNumPerLoop);

    auto rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    if (context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (context->SetTilingKey(DEFAULT_TILING_KEY) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    size_t systemWorkspaceSize = platformInfo.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = systemWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* quatShape = context->GetInputShape(QUAT_PTR_INDEX);
    gert::Shape* vQuatShape = context->GetOutputShape(V_QUAT_PTR_INDEX);
    if (quatShape == nullptr || vQuatShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (quatShape->GetDimNum() != QUAT_RANK || quatShape->GetDim(QUAT_CHANNEL_INDEX) != QUAT_CHANNEL_NUM) {
        return ge::GRAPH_FAILED;
    }

    // v_quat.shape = quat.shape = (B, 4, N)
    *vQuatShape = {quatShape->GetDim(BATCH_SIZE_INDEX), QUAT_CHANNEL_NUM, quatShape->GetDim(GAUSSIAN_NUM_INDEX)};
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto inputDataType = context->GetInputDataType(QUAT_PTR_INDEX);
    if (context->SetOutputDataType(V_QUAT_PTR_INDEX, inputDataType) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class QuatToRotmatBwd : public OpDef {
public:
    explicit QuatToRotmatBwd(const char* name) : OpDef(name)
    {
        this->Input("quat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_rotmat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_quat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingForQuatToRotmatBwd);

        // Ascend950PR (DAV_3510 / arch35) only.
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(QuatToRotmatBwd);
}  // namespace ops
