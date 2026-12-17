#include "cube_based_splatting_bwd_tiling.h"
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

    CubeBasedSplattingBwdTilingData tiling;
    auto attrs = context->GetAttrs();
    SET_ATTR_TO_TILING(batch_size, int32_t, 0);
    SET_ATTR_TO_TILING(camera_num, int32_t, 1);
    SET_ATTR_TO_TILING(num_tile, int32_t, 2);
    SET_ATTR_TO_TILING(gauss_num, int32_t, 3);
    SET_ATTR_TO_TILING(total_gauss_all_tiles, int32_t, 4);
    SET_ATTR_TO_TILING(tile_size, int32_t, 5);
    SET_ATTR_TO_TILING(render_channel_num, int32_t, 6);
    SET_ATTR_TO_TILING(use_weight_loss, int32_t, 7);
    SET_ATTR_TO_TILING(weight_dim, int32_t, 8);
    SET_ATTR_TO_TILING(lb_sched_dim, int32_t, 9);
    SET_ATTR_TO_TILING(vector_core_num, int32_t, 10);
    SET_ATTR_TO_TILING(cal_pixel, int32_t, 11);
    SET_ATTR_TO_TILING(render_channel_num_plus_one, int32_t, 12);
    SET_ATTR_TO_TILING(accuracy_backward, int32_t, 13);
    SET_ATTR_TO_TILING(weight_background, float, 14);
    // v_alpha 为 OPTIONAL 输入（索引 12）：仅在 alpha 进入 loss 时下发。
    int32_t use_alpha_grad = (context->GetOptionalInputShape(12) != nullptr) ? 1 : 0;
    tiling.set_use_alpha_grad(use_alpha_grad);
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
    GET_ATTR_BY_IDX(batch_size, int32_t, 0);
    GET_ATTR_BY_IDX(camera_num, int32_t, 1);
    GET_ATTR_BY_IDX(num_tile, int32_t, 2);
    GET_ATTR_BY_IDX(gauss_num, int32_t, 3);
    GET_ATTR_BY_IDX(total_gauss_all_tiles, int32_t, 4);
    GET_ATTR_BY_IDX(tile_size, int32_t, 5);
    GET_ATTR_BY_IDX(render_channel_num, int32_t, 6);
    GET_ATTR_BY_IDX(use_weight_loss, int32_t, 7);
    GET_ATTR_BY_IDX(weight_dim, int32_t, 8);
    GET_ATTR_BY_IDX(lb_sched_dim, int32_t, 9);
    GET_ATTR_BY_IDX(vector_core_num, int32_t, 10);
    GET_ATTR_BY_IDX(cal_pixel, int32_t, 11);
    GET_ATTR_BY_IDX(render_channel_num_plus_one, int32_t, 12);
    GET_ATTR_BY_IDX(accuracy_backward, int32_t, 13);
    GET_ATTR_BY_IDX(weight_background, float, 14);
    gert::Shape* d_gs_shape = context->GetOutputShape(0);
    d_gs_shape->AppendDim(batch_size);
    d_gs_shape->AppendDim(camera_num);
    d_gs_shape->AppendDim(render_channel_num + 6);
    d_gs_shape->AppendDim(gauss_num);
    gert::Shape* d_opacity_shape = context->GetOutputShape(1);
    d_opacity_shape->AppendDim(batch_size);
    d_opacity_shape->AppendDim(camera_num);
    d_opacity_shape->AppendDim(1);
    d_opacity_shape->AppendDim(gauss_num);
    gert::Shape* d_vi_shape = context->GetOutputShape(2);
    d_vi_shape->AppendDim(batch_size);
    d_vi_shape->AppendDim(camera_num);
    d_vi_shape->AppendDim(1);
    d_vi_shape->AppendDim(gauss_num);
    gert::Shape* alpha_max_out_shape = context->GetOutputShape(3);
    alpha_max_out_shape->AppendDim(batch_size);
    alpha_max_out_shape->AppendDim(camera_num);
    alpha_max_out_shape->AppendDim(gauss_num);
    gert::Shape* grad_abs_out_shape = context->GetOutputShape(4);
    grad_abs_out_shape->AppendDim(batch_size);
    grad_abs_out_shape->AppendDim(camera_num);
    grad_abs_out_shape->AppendDim(2);
    grad_abs_out_shape->AppendDim(gauss_num);
    gert::Shape* d_weight_background_shape = context->GetOutputShape(5);
    d_weight_background_shape->AppendDim(1);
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
    return GRAPH_SUCCESS;
}
}

namespace ops {
class CubeBasedSplattingBwd : public OpDef {
public:
    explicit CubeBasedSplattingBwd(const char* name) : OpDef(name)
    {
        this->Input("d_color_norm")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("render_color")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gs_duplicated_features")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gs_duplicated_rgbd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("tile_gs_num")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("tile_gs_start_pos")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sort_gather_gauss_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("lb_sched")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bg_color")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("opacity")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("vi")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_alpha")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("d_gs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("d_opacity")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("d_vi")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("alpha_max_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_abs_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("d_weight_background")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("batch_size")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("camera_num")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("num_tile")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("gauss_num")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("total_gauss_all_tiles")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("tile_size")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("render_channel_num")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("use_weight_loss")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("weight_dim")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("lb_sched_dim")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("vector_core_num")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("cal_pixel")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("render_channel_num_plus_one")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("accuracy_backward")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("weight_background")
            .AttrType(REQUIRED)
            .Float(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        OpAICoreConfig aicoreConfig;
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(CubeBasedSplattingBwd);
}
