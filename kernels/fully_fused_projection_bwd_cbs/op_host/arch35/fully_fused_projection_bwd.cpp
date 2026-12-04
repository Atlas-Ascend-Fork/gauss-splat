#include "fully_fused_projection_bwd_tiling.h"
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
    uint32_t coreNum = ascendcPlatform.GetCoreNumAic();
    context->SetBlockDim(coreNum);
    context->SetDynUBufSize(221184);

    FullyFusedProjectionBwdCbsTilingData tiling;
    auto attrs = context->GetAttrs();
    SET_ATTR_TO_TILING(dense_g, int32_t, 0);
    SET_ATTR_TO_TILING(slice_count, int32_t, 1);
    SET_ATTR_TO_TILING(batch_count, int32_t, 2);
    SET_ATTR_TO_TILING(camera_count, int32_t, 3);
    SET_ATTR_TO_TILING(max_compact_count, int32_t, 4);
    SET_ATTR_TO_TILING(chunk_stride, int32_t, 5);
    SET_ATTR_TO_TILING(total_tasks, int32_t, 6);
    SET_ATTR_TO_TILING(scalar_one, int32_t, 7);
    SET_ATTR_TO_TILING(feature2, int32_t, 8);
    SET_ATTR_TO_TILING(feature3, int32_t, 9);
    SET_ATTR_TO_TILING(feature4, int32_t, 10);
    SET_ATTR_TO_TILING(view_cols, int32_t, 11);
    SET_ATTR_TO_TILING(k_cols, int32_t, 12);
    SET_ATTR_TO_TILING(if_depth_correct, int32_t, 13);
    SET_ATTR_TO_TILING(image_width, int32_t, 14);
    SET_ATTR_TO_TILING(image_height, int32_t, 15);
    SET_ATTR_TO_TILING(color_dims, int32_t, 16);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t userWorkspaceSize = 0;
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
    GET_ATTR_BY_IDX(dense_g, int32_t, 0);
    GET_ATTR_BY_IDX(slice_count, int32_t, 1);
    GET_ATTR_BY_IDX(batch_count, int32_t, 2);
    GET_ATTR_BY_IDX(camera_count, int32_t, 3);
    GET_ATTR_BY_IDX(max_compact_count, int32_t, 4);
    GET_ATTR_BY_IDX(chunk_stride, int32_t, 5);
    GET_ATTR_BY_IDX(total_tasks, int32_t, 6);
    GET_ATTR_BY_IDX(scalar_one, int32_t, 7);
    GET_ATTR_BY_IDX(feature2, int32_t, 8);
    GET_ATTR_BY_IDX(feature3, int32_t, 9);
    GET_ATTR_BY_IDX(feature4, int32_t, 10);
    GET_ATTR_BY_IDX(view_cols, int32_t, 11);
    GET_ATTR_BY_IDX(k_cols, int32_t, 12);
    GET_ATTR_BY_IDX(if_depth_correct, int32_t, 13);
    GET_ATTR_BY_IDX(image_width, int32_t, 14);
    GET_ATTR_BY_IDX(image_height, int32_t, 15);
    GET_ATTR_BY_IDX(color_dims, int32_t, 16);
    gert::Shape* v_p_w_shape = context->GetOutputShape(0);
    v_p_w_shape->AppendDim(batch_count);
    v_p_w_shape->AppendDim(feature3);
    v_p_w_shape->AppendDim(dense_g);
    gert::Shape* v_quats_shape = context->GetOutputShape(1);
    v_quats_shape->AppendDim(batch_count);
    v_quats_shape->AppendDim(feature4);
    v_quats_shape->AppendDim(dense_g);
    gert::Shape* v_scales_shape = context->GetOutputShape(2);
    v_scales_shape->AppendDim(batch_count);
    v_scales_shape->AppendDim(feature3);
    v_scales_shape->AppendDim(dense_g);
    gert::Shape* v_colors_shape = context->GetOutputShape(3);
    v_colors_shape->AppendDim(batch_count);
    v_colors_shape->AppendDim(color_dims);
    v_colors_shape->AppendDim(dense_g);
    gert::Shape* v_opacities_shape = context->GetOutputShape(4);
    v_opacities_shape->AppendDim(batch_count);
    v_opacities_shape->AppendDim(dense_g);
    gert::Shape* dL_dvi_shape = context->GetOutputShape(5);
    dL_dvi_shape->AppendDim(slice_count);
    dL_dvi_shape->AppendDim(dense_g);
    gert::Shape* dL_dsigma_shape = context->GetOutputShape(6);
    dL_dsigma_shape->AppendDim(scalar_one);
    gert::Shape* v_viewmats_shape = context->GetOutputShape(7);
    v_viewmats_shape->AppendDim(slice_count);
    v_viewmats_shape->AppendDim(view_cols);
    gert::Shape* v_ks_shape = context->GetOutputShape(8);
    v_ks_shape->AppendDim(slice_count);
    v_ks_shape->AppendDim(k_cols);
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
    return GRAPH_SUCCESS;
}
}

namespace ops {
class FullyFusedProjectionBwdCbs : public OpDef {
public:
    explicit FullyFusedProjectionBwdCbs(const char* name) : OpDef(name)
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
        this->Input("ks")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_means2d_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_depths_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_conics_culling")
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
        this->Input("v_vi_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("opacities_in_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("vi_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sigma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("depths_culling")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("compensations_or_ones")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("dense_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cnt_flat")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_p_w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_quats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_scales")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_colors")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_opacities")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dL_dvi")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dL_dsigma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_viewmats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_ks")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("dense_g")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("slice_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("batch_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("camera_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("max_compact_count")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("chunk_stride")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("total_tasks")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("scalar_one")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("feature2")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("feature3")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("feature4")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("view_cols")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("k_cols")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("if_depth_correct")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("image_width")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("image_height")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("color_dims")
            .AttrType(REQUIRED)
            .Int(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        OpAICoreConfig aicoreConfig;
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(FullyFusedProjectionBwdCbs);
}
