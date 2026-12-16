/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fully_fused_projection_bwd_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
const int32_t RESERVED_WORKSPACE_SIZE = 32 * 1024 * 1024;
const int64_t RESERVED_BUFFER = 1024;
const int64_t FLOAT_SIZE = 4;
const int64_t BUFFER_SIZE = 100;
const int64_t ONE_BLOCK_FLOAT = 8;
const int64_t MEANS_PTR_INDEX = 0;
const int64_t CONICS_PTR_INDEX = 3;
const int64_t COMPENSATIONS_PTR_INDEX = 12;

const int64_t BATCH_SIZE_INDEX = 0;
const int64_t CAMERA_NUM_INDEX = 1;
const int64_t GAUSSIAN_NUM_INDEX = 2;
const int64_t MEANS_DIM = 3;
const int64_t CONICS_DIM = 4;

const int64_t UB_MAX_GAUSSIAN = 480;
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    auto platform = context->GetPlatformInfo();
    if (platform == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = platform_ascendc::PlatformAscendC(platform);
    int64_t maxCoreNum = platformInfo.GetCoreNumAiv();
    uint64_t ubSize;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto compensationsDesc = context->GetOptionalInputDesc(COMPENSATIONS_PTR_INDEX);

    const gert::StorageShape *meansShape = context->GetInputShape(MEANS_PTR_INDEX);
    const gert::StorageShape *conicsShape = context->GetInputShape(CONICS_PTR_INDEX);
    if (meansShape == nullptr || conicsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (meansShape->GetStorageShape().GetDimNum() != MEANS_DIM ||
        conicsShape->GetStorageShape().GetDimNum() != CONICS_DIM) {
        return ge::GRAPH_FAILED;
    }
    FullyFusedProjectionBwdTilingData tiling;
    int64_t hasCompensations = 0;
    if (compensationsDesc != nullptr) {
        hasCompensations = 1;
    }
    tiling.set_hasCompensations(hasCompensations);

    int64_t batchNum = meansShape->GetStorageShape().GetDim(BATCH_SIZE_INDEX);
    int64_t cameraNum = conicsShape->GetStorageShape().GetDim(CAMERA_NUM_INDEX);
    int64_t gaussNum = meansShape->GetStorageShape().GetDim(GAUSSIAN_NUM_INDEX);

    tiling.set_batchNum(batchNum);
    tiling.set_cameraNum(cameraNum);
    tiling.set_gaussNum(gaussNum);

    int64_t blockLength = 0;
    if (maxCoreNum != 0) {
        blockLength = ((gaussNum + maxCoreNum - 1) / maxCoreNum + ONE_BLOCK_FLOAT - 1) /
                        ONE_BLOCK_FLOAT * ONE_BLOCK_FLOAT;
        // The backward reverse-filter uses a 32-element sort/gather block. Keep every
        // core chunk at least one full block so small N does not corrupt the compact
        // index mapping.
        blockLength = (blockLength + 31) / 32 * 32;
    } else {
        return ge::GRAPH_FAILED;
    }
    if (blockLength != 0) {
        // Use floor so the last core absorbs the remainder. Ceil can create a
        // 1-element tail core, which is not supported by the 32-element reverse
        // filter/sort block.
        maxCoreNum = gaussNum / blockLength;
        if (maxCoreNum < 1) {
            maxCoreNum = 1;
        }
    } else {
        return ge::GRAPH_FAILED;
    }

    int64_t lastblockLength = gaussNum - blockLength * (maxCoreNum - 1);
    tiling.set_blockLength(blockLength);
    tiling.set_lastcoreNum(lastblockLength);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int32_t *widthPtr = attrs->GetAttrPointer<int32_t>(0);
    const int32_t *heightPtr = attrs->GetAttrPointer<int32_t>(1);
    if (widthPtr == nullptr || heightPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t width = *widthPtr;
    int64_t height = *heightPtr;
    tiling.set_width(width);
    tiling.set_height(height);

    int64_t ubSize_ = static_cast<int64_t>(ubSize) - RESERVED_BUFFER;
    int64_t perloopNum = ubSize_ / (BUFFER_SIZE * FLOAT_SIZE) / ONE_BLOCK_FLOAT * ONE_BLOCK_FLOAT;
    tiling.set_perloopNum(perloopNum);
    tiling.set_needCoreNum(maxCoreNum);
    size_t systemWorkspaceSize = platformInfo.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = systemWorkspaceSize + RESERVED_WORKSPACE_SIZE;
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(1);
    context->SetBlockDim(maxCoreNum);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) { return GRAPH_SUCCESS; }

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) { return ge::GRAPH_SUCCESS; }
} // namespace ge

namespace ops {
class FullyFusedProjectionBwd : public OpDef {
public:
    explicit FullyFusedProjectionBwd(const char *name) : OpDef(name)
    {
        this->Input("means")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("quats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("conics")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("viewmats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("Ks")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_means2d")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_depths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_conics")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_colors_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_opacities_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("filter")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("compensations")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_vi_culling")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("opacities")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("vi")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sigma")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("depths")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("dense_indices")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cnt")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("width").AttrType(REQUIRED).Int();
        this->Attr("height").AttrType(REQUIRED).Int();
        this->Attr("max_compact_count").AttrType(OPTIONAL).Int(1);
        this->Attr("support_features").AttrType(OPTIONAL).Int(0);
        this->Output("v_pW")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("v_quats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("v_scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("v_R")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("v_colors")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("v_opacities")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("v_viewmats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("v_ks")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("dL_dvi")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("dL_dsigma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(FullyFusedProjectionBwd);
} // namespace ops
