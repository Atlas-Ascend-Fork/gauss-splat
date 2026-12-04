#include "gaussian_filter_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

#define SET_ATTR_TO_TILING(name, dtype, idx) \
    const auto* name##_ptr = attrs->GetAttrPointer<dtype>(idx); \
    dtype name = *name##_ptr; \
    tiling.set_##name(name);
#define GET_ATTR_BY_IDX(name, dtype, idx) \
    const auto* name##_ptr = attrs->GetAttrPointer<dtype>(idx); \
    dtype name = *name##_ptr;

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // set block size
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t cubeCoreNum = ascendcPlatform.GetCoreNumAic();
    if (cubeCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(cubeCoreNum < 32 ? cubeCoreNum : 32);
    context->SetDynUBufSize(221184);

    GaussianFilterCbsTilingData tiling;
    auto attrs = context->GetAttrs();
    SET_ATTR_TO_TILING(B, int32_t, 0);
    SET_ATTR_TO_TILING(C, int32_t, 1);
    SET_ATTR_TO_TILING(N, int32_t, 2);
    SET_ATTR_TO_TILING(width, float, 3);
    SET_ATTR_TO_TILING(height, float, 4);
    SET_ATTR_TO_TILING(near_plane, float, 5);
    SET_ATTR_TO_TILING(far_plane, float, 6);
    SET_ATTR_TO_TILING(if_depth_correct, float, 7);
    SET_ATTR_TO_TILING(color_dims, int32_t, 8);
    SET_ATTR_TO_TILING(sigma_len, int32_t, 9);
    SET_ATTR_TO_TILING(M, int32_t, 10);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t userWorkspaceSize = 64 * sizeof(float);
    size_t sysWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    auto attrs = context->GetAttrs();
    GET_ATTR_BY_IDX(B, int32_t, 0);
    GET_ATTR_BY_IDX(C, int32_t, 1);
    GET_ATTR_BY_IDX(N, int32_t, 2);
    GET_ATTR_BY_IDX(width, float, 3);
    GET_ATTR_BY_IDX(height, float, 4);
    GET_ATTR_BY_IDX(near_plane, float, 5);
    GET_ATTR_BY_IDX(far_plane, float, 6);
    GET_ATTR_BY_IDX(if_depth_correct, float, 7);
    GET_ATTR_BY_IDX(color_dims, int32_t, 8);
    GET_ATTR_BY_IDX(sigma_len, int32_t, 9);
    GET_ATTR_BY_IDX(M, int32_t, 10);
    gert::Shape* means_culling_shape = context->GetOutputShape(0);
    means_culling_shape->AppendDim(B);
    means_culling_shape->AppendDim(C);
    means_culling_shape->AppendDim(color_dims);
    means_culling_shape->AppendDim(N);
    gert::Shape* colors_culling_shape = context->GetOutputShape(1);
    colors_culling_shape->AppendDim(B);
    colors_culling_shape->AppendDim(C);
    colors_culling_shape->AppendDim(7);
    colors_culling_shape->AppendDim(N);
    gert::Shape* quats_culling_shape = context->GetOutputShape(2);
    quats_culling_shape->AppendDim(B);
    quats_culling_shape->AppendDim(C);
    quats_culling_shape->AppendDim(4);
    quats_culling_shape->AppendDim(N);
    gert::Shape* scales_culling_shape = context->GetOutputShape(3);
    scales_culling_shape->AppendDim(B);
    scales_culling_shape->AppendDim(C);
    scales_culling_shape->AppendDim(color_dims);
    scales_culling_shape->AppendDim(N);
    gert::Shape* means2d_culling_shape = context->GetOutputShape(4);
    means2d_culling_shape->AppendDim(B);
    means2d_culling_shape->AppendDim(C);
    means2d_culling_shape->AppendDim(2);
    means2d_culling_shape->AppendDim(N);
    gert::Shape* depths_culling_shape = context->GetOutputShape(5);
    depths_culling_shape->AppendDim(B);
    depths_culling_shape->AppendDim(C);
    depths_culling_shape->AppendDim(N);
    gert::Shape* radius_culling_shape = context->GetOutputShape(6);
    radius_culling_shape->AppendDim(B);
    radius_culling_shape->AppendDim(C);
    radius_culling_shape->AppendDim(2);
    radius_culling_shape->AppendDim(N);
    gert::Shape* covars2d_culling_shape = context->GetOutputShape(7);
    covars2d_culling_shape->AppendDim(B);
    covars2d_culling_shape->AppendDim(C);
    covars2d_culling_shape->AppendDim(color_dims);
    covars2d_culling_shape->AppendDim(N);
    gert::Shape* conics_culling_shape = context->GetOutputShape(8);
    conics_culling_shape->AppendDim(B);
    conics_culling_shape->AppendDim(C);
    conics_culling_shape->AppendDim(color_dims);
    conics_culling_shape->AppendDim(N);
    gert::Shape* opacities_culling_shape = context->GetOutputShape(9);
    opacities_culling_shape->AppendDim(B);
    opacities_culling_shape->AppendDim(C);
    opacities_culling_shape->AppendDim(N);
    gert::Shape* vi_culling_shape = context->GetOutputShape(10);
    vi_culling_shape->AppendDim(B);
    vi_culling_shape->AppendDim(C);
    vi_culling_shape->AppendDim(N);
    gert::Shape* compensations_culling_shape = context->GetOutputShape(11);
    compensations_culling_shape->AppendDim(B);
    compensations_culling_shape->AppendDim(C);
    compensations_culling_shape->AppendDim(N);
    gert::Shape* filter_float_shape = context->GetOutputShape(12);
    filter_float_shape->AppendDim(B);
    filter_float_shape->AppendDim(C);
    filter_float_shape->AppendDim(N);
    gert::Shape* cnt_float_shape = context->GetOutputShape(13);
    cnt_float_shape->AppendDim(B);
    cnt_float_shape->AppendDim(C);
    gert::Shape* dense_indices_shape = context->GetOutputShape(14);
    dense_indices_shape->AppendDim(B);
    dense_indices_shape->AppendDim(C);
    dense_indices_shape->AppendDim(N);
    gert::Shape* proj_filter_packed_shape = context->GetOutputShape(15);
    proj_filter_packed_shape->AppendDim(B);
    proj_filter_packed_shape->AppendDim(C);
    proj_filter_packed_shape->AppendDim(M);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    context->SetOutputDataType(3, ge::DT_FLOAT);
    context->SetOutputDataType(4, ge::DT_FLOAT);
    context->SetOutputDataType(5, ge::DT_FLOAT);
    context->SetOutputDataType(6, ge::DT_FLOAT);
    context->SetOutputDataType(7, ge::DT_FLOAT);
    context->SetOutputDataType(8, ge::DT_FLOAT);
    context->SetOutputDataType(9, ge::DT_FLOAT);
    context->SetOutputDataType(10, ge::DT_FLOAT);
    context->SetOutputDataType(11, ge::DT_FLOAT);
    context->SetOutputDataType(12, ge::DT_FLOAT);
    context->SetOutputDataType(13, ge::DT_FLOAT);
    context->SetOutputDataType(14, ge::DT_INT32);
    context->SetOutputDataType(15, ge::DT_UINT8);
    return GRAPH_SUCCESS;
}
}

namespace ops {
class GaussianFilterCbs : public OpDef {
public:
    explicit GaussianFilterCbs(const char* name) : OpDef(name)
    {
        this->Input("means")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("colors")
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
        this->Input("det")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("depths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("means2d")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("radius_in")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("conics")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("covars2d")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("opacities")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("compensations")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("vi")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sigma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("means_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("colors_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("quats_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("scales_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("means2d_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("depths_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("radius_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("covars2d_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("conics_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("opacities_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("vi_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("compensations_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("filter_float")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("cnt_float")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dense_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("proj_filter_packed")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("B")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("C")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("N")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("width")
            .AttrType(REQUIRED)
            .Float(0);
        this->Attr("height")
            .AttrType(REQUIRED)
            .Float(0);
        this->Attr("near_plane")
            .AttrType(REQUIRED)
            .Float(0);
        this->Attr("far_plane")
            .AttrType(REQUIRED)
            .Float(0);
        this->Attr("if_depth_correct")
            .AttrType(REQUIRED)
            .Float(0);
        this->Attr("color_dims")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("sigma_len")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("M")
            .AttrType(REQUIRED)
            .Int(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(GaussianFilterCbs);
}
