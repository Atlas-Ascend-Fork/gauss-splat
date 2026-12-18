/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_forward/op_host/arch35/fused_ssim_forward.cpp
//
// FusedSsimForward（arch35 / Ascend950PR）算子定义（OpDef）与图模式形状 / 类型推导。
//
//   输入：x / y / weight（REQUIRED，float32 ND）、mask（OPTIONAL，索引 3；空指针 = 无 mask）
//   属性：window_size（REQUIRED，Int；奇数 1..15）
//   输出：score [1]、v_mu1 / v_mu2 / v_s12 / v_s11 [B,C,H,W]（均 REQUIRED，float32 ND）
//         v_mu1 = s 对 mu1 的导数系数（mu1 = G(x)，x 的窗口均值）；
//         v_mu2 = s 对 mu2 的导数系数（mu2 = G(y)）；
//         v_s12 = s 对 s12 的导数系数（s12 = G(x·y)，互相关）；
//         v_s11 = s 对 s11 的导数系数（s11 = G(x²)；与 s22 = G(y²) 相同，实现含公共因子 2，
//                 即 2·∂s/∂s11 = 2·∂s/∂s22）；四图均已乘 M / D_safe 归一化（无 mask 时 M ≡ 1、D_safe = N）。
//   InferShape：score → [1]；v_mu1/v_mu2/v_s12/v_s11 → x.shape（符号化，不依赖 mask）
//   InferDataType：全部 FLOAT
//   Tiling：FusedSsimForwardTilingFunc（本文件），经 AICore().SetTiling 注册；
//   AICore 配置：AddConfig("ascend950")。
// =============================================================================

#include <limits>

#include "fused_ssim_forward_tiling.h"
#include "../../op_kernel/arch35/fused_ssim_forward_tiling_key.h"
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t kWorkspaceNum = 1;
constexpr size_t kMaskIdx = 3;
constexpr int64_t kMaxNumel = std::numeric_limits<int32_t>::max();  // int32 设备寻址上限
constexpr int64_t kMaxSpatialDim = kMaxNumel - 1024;
constexpr int64_t kMaxWindow = 15;
constexpr int64_t kWeightLen = 16;
constexpr uint32_t kScheduleMode = 1;           // forward 使用 SyncAll<true>()，必须下发
constexpr uint32_t kMaxBlockDim = 64;           // kernel 归约缓冲固定 64 行
constexpr uint32_t kUbReserveFloats = 1024;     // 预留 4 KiB
constexpr uint32_t kConstFloats = 4416;         // ubW 64 + ubP 64 + ubR 4096 + ubS 192
constexpr uint32_t kMaskPartialFloats = 128;    // 有 mask 时的 [2, 64] 统计 partial
constexpr uint32_t kMaxTileW = 256;
constexpr uint32_t kAlignFloats = 64;           // 64 float = 256 B
constexpr uint32_t kPatchBufNum = 2;
constexpr uint32_t kHorizontalPlaneNum = 5;
constexpr uint32_t kOutputPlaneNum = 4;

inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

ge::graphStatus CheckInputs(gert::TilingContext* context, optiling::FusedSsimForwardTilingData* td)
{
    const gert::StorageShape* xStorage = context->GetInputShape(0);
    const gert::StorageShape* yStorage = context->GetInputShape(1);
    const gert::StorageShape* wStorage = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, yStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, wStorage);
    const gert::Shape xShape = xStorage->GetStorageShape();
    const gert::Shape yShape = yStorage->GetStorageShape();
    const gert::Shape wShape = wStorage->GetStorageShape();
    const int64_t numel = xShape.GetShapeSize();
    OP_CHECK_IF(xShape.GetDimNum() != 4 || yShape != xShape || numel < 1 || numel > kMaxNumel,
                OP_LOGE(context, "x/y must be same-shape 4-D non-empty tensors with numel <= 2^31-1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(xShape.GetDim(2) > kMaxSpatialDim || xShape.GetDim(3) > kMaxSpatialDim,
                OP_LOGE(context, "H/W must not exceed 2^31-1-1024"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(wShape.GetDimNum() != 1 || wShape.GetDim(0) != kWeightLen,
                OP_LOGE(context, "weight must be [16]"), return ge::GRAPH_FAILED);

    const gert::StorageShape* scoreStorage = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, scoreStorage);
    const gert::Shape scoreShape = scoreStorage->GetStorageShape();
    OP_CHECK_IF(scoreShape.GetDimNum() != 1 || scoreShape.GetDim(0) != 1,
                OP_LOGE(context, "score must be [1]"), return ge::GRAPH_FAILED);
    for (size_t i = 1; i < 5; ++i) {
        const gert::StorageShape* outStorage = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outStorage);
        OP_CHECK_IF(outStorage->GetStorageShape() != xShape,
                    OP_LOGE(context, "v_mu1/v_mu2/v_s12/v_s11 must have the same shape as x"),
                    return ge::GRAPH_FAILED);
    }

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* windowSizePtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, windowSizePtr);
    const int64_t windowSize = *windowSizePtr;
    OP_CHECK_IF(windowSize < 1 || windowSize > kMaxWindow || (windowSize % 2) == 0,
                OP_LOGE(context, "window_size must be an odd number in [1, 15]"), return ge::GRAPH_FAILED);

    td->set_B(static_cast<uint32_t>(xShape.GetDim(0)));
    td->set_C(static_cast<uint32_t>(xShape.GetDim(1)));
    td->set_H(static_cast<uint32_t>(xShape.GetDim(2)));
    td->set_W(static_cast<uint32_t>(xShape.GetDim(3)));
    td->set_windowSize(static_cast<uint32_t>(windowSize));
    td->set_hasMask(0);

    const gert::StorageShape* maskShape = context->GetOptionalInputShape(kMaskIdx);
    if (maskShape == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const gert::Shape mShape = maskShape->GetStorageShape();
    const auto* maskDesc = context->GetOptionalInputDesc(kMaskIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskDesc);
    const bool maskOk = (mShape.GetDimNum() == 4) && (mShape.GetDim(0) == xShape.GetDim(0)) &&
                        (mShape.GetDim(1) == 1) && (mShape.GetDim(2) == xShape.GetDim(2)) &&
                        (mShape.GetDim(3) == xShape.GetDim(3)) &&
                        (maskDesc->GetDataType() == ge::DT_FLOAT) &&
                        (maskDesc->GetStorageFormat() == ge::FORMAT_ND);
    OP_CHECK_IF(!maskOk, OP_LOGE(context, "mask must be [B,1,H,W] float32 ND"), return ge::GRAPH_FAILED);
    td->set_hasMask(1);
    return ge::GRAPH_SUCCESS;
}

// 按 UB 容量闭式反解 TH：Bytes/4 = TH·(2P + (9+M)·A) + (K-1)·(2P + 5A) + 4416 + 128·M
void ComputeGeometry(uint32_t W, uint32_t H, uint32_t K, uint32_t hasMask, uint64_t ubSize,
                     uint32_t* tileW, uint32_t* tileH)
{
    const uint32_t fFull = static_cast<uint32_t>(ubSize / sizeof(float));
    const uint32_t fImpl = (fFull > kUbReserveFloats) ? (fFull - kUbReserveFloats) : fFull;
    *tileW = (W < kMaxTileW) ? W : kMaxTileW;
    const uint32_t a = CeilDiv(*tileW, kAlignFloats) * kAlignFloats;
    const uint32_t p = CeilDiv(*tileW + K - 1, kAlignFloats) * kAlignFloats;
    const uint32_t halo = (K - 1) * (kPatchBufNum * p + kHorizontalPlaneNum * a);
    const uint32_t perRow = kPatchBufNum * p + (kOutputPlaneNum + kHorizontalPlaneNum + hasMask) * a;
    const uint32_t fixed = kConstFloats + kMaskPartialFloats * hasMask;
    int64_t capacity = (static_cast<int64_t>(fImpl) - static_cast<int64_t>(fixed) -
                        static_cast<int64_t>(halo)) / static_cast<int64_t>(perRow);
    if (capacity < 1) {
        capacity = 1;
    }
    *tileH = (static_cast<uint64_t>(capacity) < H) ? static_cast<uint32_t>(capacity) : H;
}
} // namespace

namespace optiling {
ge::graphStatus FusedSsimForwardTilingFunc(gert::TilingContext* context)
{
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    int64_t aivNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum <= 0, OP_LOGE(context, "GetCoreNumAiv must be positive"), return ge::GRAPH_FAILED);
    if (aivNum > kMaxBlockDim) {
        aivNum = kMaxBlockDim;
    }
    const uint32_t coreNum = static_cast<uint32_t>(aivNum);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    FusedSsimForwardTilingData td;
    if (CheckInputs(context, &td) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    uint32_t tileW = 0;
    uint32_t tileH = 0;
    ComputeGeometry(td.get_W(), td.get_H(), td.get_windowSize(), td.get_hasMask(), ubSize, &tileW, &tileH);
    td.set_tileW(tileW);
    td.set_tileH(tileH);
    td.set_workerNum(coreNum);
    td.set_ubSize(static_cast<uint32_t>(ubSize));

    size_t* ws = context->GetWorkspaceSizes(kWorkspaceNum);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = platform.GetLibApiWorkSpaceSize() +
            static_cast<size_t>(coreNum) * kAlignFloats * sizeof(float) * (1 + td.get_hasMask());

    td.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(td.GetDataSize());
    OP_LOGI(context, "tiling: B=%u C=%u H=%u W=%u windowSize=%u hasMask=%u tileH=%u tileW=%u workerNum=%u",
            td.get_B(), td.get_C(), td.get_H(), td.get_W(), td.get_windowSize(), td.get_hasMask(),
            td.get_tileH(), td.get_tileW(), td.get_workerNum());

    OP_CHECK_IF(context->SetBlockDim(coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to set BlockDim!"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetScheduleMode(kScheduleMode) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to set ScheduleMode!"), return ge::GRAPH_FAILED);
    ASCENDC_TPL_SEL_PARAM(context, td.get_hasMask());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return GRAPH_FAILED;
    }
    // score → [1]；v_mu1 / v_mu2 / v_s12 / v_s11 → x.shape（符号化 BCHW，支持动态 shape）
    gert::Shape *scoreShape = context->GetOutputShape(0);
    if (scoreShape == nullptr) {
        return GRAPH_FAILED;
    }
    scoreShape->SetDimNum(0);
    scoreShape->AppendDim(1);
    for (int32_t i = 1; i <= 4; ++i) {
        gert::Shape *outShape = context->GetOutputShape(i);
        if (outShape == nullptr) {
            return GRAPH_FAILED;
        }
        *outShape = *xShape;
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    // 全部输出固定为 float32
    for (int32_t i = 0; i < 5; i++) {
        OP_CHECK_IF(context->SetOutputDataType(i, ge::DT_FLOAT) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "Failed to set output dtype for index %d!", i), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class FusedSsimForward : public OpDef {
public:
    explicit FusedSsimForward(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 可选权重 mask（索引 3）：aclnn 空指针 = 无 mask；形状固定为 B1HW [B,1,H,W]
        this->Input("mask")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("score")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_mu1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_mu2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_s12")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_s11")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("window_size").AttrType(REQUIRED).Int();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::FusedSsimForwardTilingFunc);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(FusedSsimForward);
} // namespace ops

