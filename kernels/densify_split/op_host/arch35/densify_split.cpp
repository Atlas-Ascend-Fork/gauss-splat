/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "densify_split_tiling.h"
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

#define SET_ATTR_TO_TILING(name, dtype, idx)                                                                           \
    const auto *name##_ptr = attrs->GetAttrPointer<dtype>(idx);                                                        \
    dtype name = *name##_ptr;                                                                                          \
    tiling.set_##name(name);
#define GET_ATTR_BY_IDX(name, dtype, idx)                                                                              \
    const auto *name##_ptr = attrs->GetAttrPointer<dtype>(idx);                                                        \
    dtype name = *name##_ptr;

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    // set block size
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "platform info is null");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        OP_LOGE(context->GetNodeName(), "GetCoreNumAiv() returned 0, platform info abnormal");
        return ge::GRAPH_FAILED;
    }
    context->SetDynUBufSize(221184);

    DensifySplitTilingData tiling;
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context->GetNodeName(), "attrs is null");
        return ge::GRAPH_FAILED;
    }
    SET_ATTR_TO_TILING(n, int32_t, 0);
    SET_ATTR_TO_TILING(m, int32_t, 1);
    SET_ATTR_TO_TILING(clones, int32_t, 2);
    SET_ATTR_TO_TILING(splits, int32_t, 3);
    SET_ATTR_TO_TILING(kdc, int32_t, 4);
    SET_ATTR_TO_TILING(ksh, int32_t, 5);
    SET_ATTR_TO_TILING(kdo, int32_t, 6);
    SET_ATTR_TO_TILING(kro, int32_t, 7);
    SET_ATTR_TO_TILING(fdc, int32_t, 8);
    SET_ATTR_TO_TILING(fsh, int32_t, 9);
    SET_ATTR_TO_TILING(fdo, int32_t, 10);
    SET_ATTR_TO_TILING(fro, int32_t, 11);
    SET_ATTR_TO_TILING(blocks, int32_t, 12);
    SET_ATTR_TO_TILING(long_axis, int32_t, 13);
    SET_ATTR_TO_TILING(edc, int32_t, 14);
    SET_ATTR_TO_TILING(sample_cols, int32_t, 15);

    const int64_t n64 = n;
    const int64_t expectBlocks = (n64 + 895) / 896;
    if (n <= 0 || m < 0 || clones < 0 || splits < 0 || blocks < 0 || kdc < 0 || ksh < 0 || kdo < 0 || kro < 0) {
        OP_LOGE(context->GetNodeName(),
                "invalid counts: n=%d m=%d clones=%d splits=%d blocks=%d kdc=%d ksh=%d kdo=%d kro=%d", n, m, clones,
                splits, blocks, kdc, ksh, kdo, kro);
        return ge::GRAPH_FAILED;
    }
    if (static_cast<int64_t>(clones) + 2 * static_cast<int64_t>(splits) != m) {
        OP_LOGE(context->GetNodeName(), "m(%d) != clones(%d) + 2*splits(%d)", m, clones, splits);
        return ge::GRAPH_FAILED;
    }
    if (static_cast<int64_t>(blocks) != expectBlocks) {
        OP_LOGE(context->GetNodeName(), "blocks(%d) != ceil(n/896)(%lld), n=%d", blocks,
                static_cast<long long>(expectBlocks), n);
        return ge::GRAPH_FAILED;
    }
    if ((long_axis != 0 && long_axis != 1) || (edc != 0 && edc != 1)) {
        OP_LOGE(context->GetNodeName(), "long_axis(%d)/edc(%d) must be 0 or 1", long_axis, edc);
        return ge::GRAPH_FAILED;
    }
    const int32_t expectSampleCols = (long_axis == 0) ? 2 * splits : 0;
    if (sample_cols != expectSampleCols) {
        OP_LOGE(context->GetNodeName(), "sample_cols(%d) != expected(%d), long_axis=%d splits=%d", sample_cols,
                expectSampleCols, long_axis, splits);
        return ge::GRAPH_FAILED;
    }
    if (static_cast<int64_t>(fdc) != 3LL * static_cast<int64_t>(kdc) ||
        static_cast<int64_t>(fsh) != 3LL * static_cast<int64_t>(ksh) || fdo != kdo || fro != kro) {
        OP_LOGE(context->GetNodeName(),
                "feature channel mismatch: fdc=%d/kdc=%d fsh=%d/ksh=%d fdo=%d/kdo=%d fro=%d/kro=%d", fdc, kdc, fsh, ksh,
                fdo, kdo, fro, kro);
        return ge::GRAPH_FAILED;
    }
    if (blocks <= 0) {
        OP_LOGE(context->GetNodeName(), "blocks(%d) must be positive, n=%d", blocks, n);
        return ge::GRAPH_FAILED;
    }
    const uint32_t blockDim = coreNum < static_cast<uint32_t>(blocks) ? coreNum : static_cast<uint32_t>(blocks);
    constexpr uint32_t batchModeSchedule = 1;
    context->SetBlockDim(blockDim);
    const auto scheduleRet = context->SetScheduleMode(batchModeSchedule);
    if (scheduleRet != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "SetScheduleMode failed");
        return scheduleRet;
    }

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    const uint32_t countsLen = 2 * static_cast<uint32_t>(blocks);
    const uint32_t basesOffset = ((countsLen + 31) / 32) * 32;
    size_t userWorkspaceSize = (static_cast<size_t>(basesOffset) + countsLen) * sizeof(int32_t);
    size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    auto attrs = context->GetAttrs();
    GET_ATTR_BY_IDX(n, int32_t, 0);
    GET_ATTR_BY_IDX(m, int32_t, 1);
    GET_ATTR_BY_IDX(clones, int32_t, 2);
    GET_ATTR_BY_IDX(splits, int32_t, 3);
    GET_ATTR_BY_IDX(kdc, int32_t, 4);
    GET_ATTR_BY_IDX(ksh, int32_t, 5);
    GET_ATTR_BY_IDX(kdo, int32_t, 6);
    GET_ATTR_BY_IDX(kro, int32_t, 7);
    GET_ATTR_BY_IDX(fdc, int32_t, 8);
    GET_ATTR_BY_IDX(fsh, int32_t, 9);
    GET_ATTR_BY_IDX(fdo, int32_t, 10);
    GET_ATTR_BY_IDX(fro, int32_t, 11);
    GET_ATTR_BY_IDX(blocks, int32_t, 12);
    GET_ATTR_BY_IDX(long_axis, int32_t, 13);
    GET_ATTR_BY_IDX(edc, int32_t, 14);
    GET_ATTR_BY_IDX(sample_cols, int32_t, 15);
    gert::Shape *om_shape = context->GetOutputShape(0);
    om_shape->AppendDim(3);
    om_shape->AppendDim(m);
    gert::Shape *oq_shape = context->GetOutputShape(1);
    oq_shape->AppendDim(4);
    oq_shape->AppendDim(m);
    gert::Shape *os_shape = context->GetOutputShape(2);
    os_shape->AppendDim(3);
    os_shape->AppendDim(m);
    gert::Shape *oo_shape = context->GetOutputShape(3);
    oo_shape->AppendDim(m);
    oo_shape->AppendDim(1);
    gert::Shape *odc_shape = context->GetOutputShape(4);
    odc_shape->AppendDim(kdc);
    odc_shape->AppendDim(3);
    odc_shape->AppendDim(m);
    gert::Shape *osh_shape = context->GetOutputShape(5);
    osh_shape->AppendDim(ksh);
    osh_shape->AppendDim(3);
    osh_shape->AppendDim(m);
    gert::Shape *odo_shape = context->GetOutputShape(6);
    odo_shape->AppendDim(kdo);
    odo_shape->AppendDim(1);
    odo_shape->AppendDim(m);
    gert::Shape *oro_shape = context->GetOutputShape(7);
    oro_shape->AppendDim(kro);
    oro_shape->AppendDim(1);
    oro_shape->AppendDim(m);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    context->SetOutputDataType(3, ge::DT_FLOAT);
    context->SetOutputDataType(4, ge::DT_FLOAT);
    context->SetOutputDataType(5, ge::DT_FLOAT);
    context->SetOutputDataType(6, ge::DT_FLOAT);
    context->SetOutputDataType(7, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class DensifySplit : public OpDef {
public:
    explicit DensifySplit(const char *name) : OpDef(name)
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
        this->Input("raw_scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("raw_opacity")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("opacity")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("dc")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sh")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("features_do")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("ro")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("clone_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("split_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("noise")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("om")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("oq")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("os")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("oo")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("odc")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("osh")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("odo")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("oro")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("n").AttrType(REQUIRED).Int(0);
        this->Attr("m").AttrType(REQUIRED).Int(0);
        this->Attr("clones").AttrType(REQUIRED).Int(0);
        this->Attr("splits").AttrType(REQUIRED).Int(0);
        this->Attr("kdc").AttrType(REQUIRED).Int(0);
        this->Attr("ksh").AttrType(REQUIRED).Int(0);
        this->Attr("kdo").AttrType(REQUIRED).Int(0);
        this->Attr("kro").AttrType(REQUIRED).Int(0);
        this->Attr("fdc").AttrType(REQUIRED).Int(0);
        this->Attr("fsh").AttrType(REQUIRED).Int(0);
        this->Attr("fdo").AttrType(REQUIRED).Int(0);
        this->Attr("fro").AttrType(REQUIRED).Int(0);
        this->Attr("blocks").AttrType(REQUIRED).Int(0);
        this->Attr("long_axis").AttrType(REQUIRED).Int(0);
        this->Attr("edc").AttrType(REQUIRED).Int(0);
        this->Attr("sample_cols").AttrType(REQUIRED).Int(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(DensifySplit);
} // namespace ops
