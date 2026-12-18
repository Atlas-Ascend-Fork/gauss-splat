/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of the CANN Open Software
 * License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

// =============================================================================
// kernels/fused_ssim_backward/op_host/arch35/fused_ssim_backward.cpp
//
// FusedSsimBackward（arch35 / Ascend950PR）算子定义（OpDef）与图模式形状 / 类型推导。
// 输入为 forward 保存的导数图 v_mu1 / v_mu2 / v_s12 / v_s11，已含 M / D_safe 归一化：
//   v_mu1 = s 对 mu1 的导数系数（mu1 = G(x)）；v_mu2 = s 对 mu2 的导数系数（mu2 = G(y)）；
//   v_s12 = s 对 s12 的导数系数（s12 = G(x·y)）；v_s11 = s 对 s11 的导数系数
//   （s11 = G(x²)；与 s22 = G(y²) 相同，实现含公共因子 2，即 2·∂s/∂s11 = 2·∂s/∂s22）；
//   反向公式：dx = G(v_mu1) + y·G(v_s12) + x·G(v_s11)，dy = G(v_mu2) + x·G(v_s12) + y·G(v_s11)。
// M 为 mask 权重（无 mask 时 M ≡ 1），D = ΣM，D_safe = D > 0 ? D : 1（无 mask 时 D_safe = B·C·H·W）。
//
//   输入：x / y / weight / v_mu1 / v_mu2 / v_s12 / v_s11 / grad_score（8 个，全部 REQUIRED，float32 ND；无可选输入）
//   属性：window_size（REQUIRED，Int；奇数 1..15，须与 forward 一致）
//   输出：dx / dy（REQUIRED，float32 ND）
//   InferShape：dx / dy → x.shape（符号化 BCHW，支持动态 shape）
//   InferDataType：全部 FLOAT
//   Tiling：FusedSsimBackwardTilingFunc（本文件），经 AICore().SetTiling 注册；
//   AICore 配置：AddConfig("ascend950")。
//
// 与 arch22 接口的差异：移除 grad_ssim_map / mu1 / mu2 / S11 / S22 / S12 输入与
// need_grad_img2 属性；输出 grad_img1 / grad_img2 更名为 dx / dy，始终同时计算。
// =============================================================================

#include <limits>

#include "fused_ssim_backward_tiling.h"
#include "op_common/log/log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t kWorkspaceNum = 1;
constexpr int64_t kMaxNumel = std::numeric_limits<int32_t>::max();  // int32 设备寻址上限
constexpr int64_t kMaxSpatialDim = kMaxNumel - 1024;
constexpr int64_t kMaxWindow = 15;
constexpr int64_t kWeightLen = 16;
constexpr uint32_t kUbReserveFloats = 1024;     // 预留 4 KiB
constexpr uint32_t kConstFloats = 128;          // weight 抽头 64 + grad_score / scale 行 64
constexpr uint32_t kMaxTileW = 256;
constexpr uint32_t kAlignFloats = 64;           // 64 float = 256 B
constexpr uint32_t kHorizontalPlaneNum = 4;
constexpr uint32_t kTilePlaneNum = 4;

inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

ge::graphStatus CheckInputs(gert::TilingContext* context, optiling::FusedSsimBackwardTilingData* td)
{
    const gert::StorageShape* xStorage = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorage);
    const gert::Shape xShape = xStorage->GetStorageShape();
    const int64_t numel = xShape.GetShapeSize();
    OP_CHECK_IF(xShape.GetDimNum() != 4 || numel < 1 || numel > kMaxNumel,
                OP_LOGE(context, "x must be a 4-D non-empty tensor with numel <= 2^31-1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(xShape.GetDim(2) > kMaxSpatialDim || xShape.GetDim(3) > kMaxSpatialDim,
                OP_LOGE(context, "H/W must not exceed 2^31-1-1024"), return ge::GRAPH_FAILED);

    static const size_t sameShapeInputs[] = {1, 3, 4, 5, 6};
    for (size_t i = 0; i < sizeof(sameShapeInputs) / sizeof(sameShapeInputs[0]); ++i) {
        const gert::StorageShape* inStorage = context->GetInputShape(sameShapeInputs[i]);
        OP_CHECK_NULL_WITH_CONTEXT(context, inStorage);
        OP_CHECK_IF(inStorage->GetStorageShape() != xShape,
                    OP_LOGE(context, "y/v_mu1/v_mu2/v_s12/v_s11 must have the same shape as x"),
                    return ge::GRAPH_FAILED);
    }
    for (size_t i = 0; i < 2; ++i) {
        const gert::StorageShape* outStorage = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outStorage);
        OP_CHECK_IF(outStorage->GetStorageShape() != xShape,
                    OP_LOGE(context, "dx/dy must have the same shape as x"), return ge::GRAPH_FAILED);
    }

    const gert::StorageShape* wStorage = context->GetInputShape(2);
    const gert::StorageShape* gradStorage = context->GetInputShape(7);
    OP_CHECK_NULL_WITH_CONTEXT(context, wStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradStorage);
    const gert::Shape wShape = wStorage->GetStorageShape();
    const gert::Shape gradShape = gradStorage->GetStorageShape();
    OP_CHECK_IF(wShape.GetDimNum() != 1 || wShape.GetDim(0) != kWeightLen,
                OP_LOGE(context, "weight must be [16]"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(gradShape.GetDimNum() != 1 || gradShape.GetDim(0) != 1,
                OP_LOGE(context, "grad_score must be [1]"), return ge::GRAPH_FAILED);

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
    return ge::GRAPH_SUCCESS;
}

// 按 UB 容量闭式反解 TH：Bytes/4 = TH·(P + 8A) + (K-1)·(P + 4A) + 128
void ComputeGeometry(uint32_t W, uint32_t H, uint32_t K, uint64_t ubSize, uint32_t* tileW, uint32_t* tileH)
{
    const uint32_t fFull = static_cast<uint32_t>(ubSize / sizeof(float));
    const uint32_t fImpl = (fFull > kUbReserveFloats) ? (fFull - kUbReserveFloats) : fFull;
    *tileW = (W < kMaxTileW) ? W : kMaxTileW;
    const uint32_t a = CeilDiv(*tileW, kAlignFloats) * kAlignFloats;
    const uint32_t p = CeilDiv(*tileW + K - 1, kAlignFloats) * kAlignFloats;
    const uint32_t halo = (K - 1) * (p + kHorizontalPlaneNum * a);
    const uint32_t perRow = p + (kHorizontalPlaneNum + kTilePlaneNum) * a;
    int64_t capacity = (static_cast<int64_t>(fImpl) - static_cast<int64_t>(kConstFloats) -
                        static_cast<int64_t>(halo)) / static_cast<int64_t>(perRow);
    if (capacity < 1) {
        capacity = 1;
    }
    *tileH = (static_cast<uint64_t>(capacity) < H) ? static_cast<uint32_t>(capacity) : H;
}
} // namespace

namespace optiling {
ge::graphStatus FusedSsimBackwardTilingFunc(gert::TilingContext* context)
{
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    int64_t aivNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum <= 0, OP_LOGE(context, "GetCoreNumAiv must be positive"), return ge::GRAPH_FAILED);
    const uint32_t coreNum = static_cast<uint32_t>(aivNum);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    FusedSsimBackwardTilingData td;
    if (CheckInputs(context, &td) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    uint32_t tileW = 0;
    uint32_t tileH = 0;
    ComputeGeometry(td.get_W(), td.get_H(), td.get_windowSize(), ubSize, &tileW, &tileH);
    td.set_tileW(tileW);
    td.set_tileH(tileH);
    td.set_workerNum(coreNum);
    td.set_ubSize(static_cast<uint32_t>(ubSize));

    size_t* ws = context->GetWorkspaceSizes(kWorkspaceNum);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = platform.GetLibApiWorkSpaceSize();

    td.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(td.GetDataSize());
    OP_LOGI(context, "tiling: B=%u C=%u H=%u W=%u windowSize=%u tileH=%u tileW=%u workerNum=%u",
            td.get_B(), td.get_C(), td.get_H(), td.get_W(), td.get_windowSize(),
            td.get_tileH(), td.get_tileW(), td.get_workerNum());

    OP_CHECK_IF(context->SetBlockDim(coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to set BlockDim!"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetTilingKey(0) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Failed to set TilingKey!"), return ge::GRAPH_FAILED);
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
    // dx / dy → x.shape（符号化 BCHW，支持动态 shape）
    for (int32_t i = 0; i < 2; ++i) {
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
    // 输出固定为 float32
    for (int32_t i = 0; i < 2; i++) {
        OP_CHECK_IF(context->SetOutputDataType(i, ge::DT_FLOAT) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "Failed to set output dtype for index %d!", i), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class FusedSsimBackward : public OpDef {
public:
    explicit FusedSsimBackward(const char *name) : OpDef(name)
    {
        // 8 个输入全部 REQUIRED（顺序即索引：x, y, weight, v_mu1, v_mu2, v_s12, v_s11, grad_score）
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
        // forward 保存的 4 张导数图（已含 M / D_safe 归一化，定义见文件头）
        this->Input("v_mu1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_mu2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_s12")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_s11")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 上游对 score 的标量梯度：设备侧张量 [1]（严格 1 维；reshape 由 Python 绑定层负责）
        this->Input("grad_score")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dy")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("window_size").AttrType(REQUIRED).Int();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::FusedSsimBackwardTilingFunc);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(FusedSsimBackward);
} // namespace ops

