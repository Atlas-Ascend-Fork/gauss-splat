#include "cube_based_splatting_cube_tiling.h"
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
    context->SetDynUBufSize(221184);

    CubeBasedSplattingCubeTilingData tiling;
    auto attrs = context->GetAttrs();
    SET_ATTR_TO_TILING(batch_size, int32_t, 0);
    SET_ATTR_TO_TILING(camera_num, int32_t, 1);
    SET_ATTR_TO_TILING(num_tile, int32_t, 2);
    SET_ATTR_TO_TILING(gauss_num, int32_t, 3);
    SET_ATTR_TO_TILING(tile_size, int32_t, 4);
    SET_ATTR_TO_TILING(color_dims, int32_t, 5);
    SET_ATTR_TO_TILING(total_gauss_all_tiles, int32_t, 6);
    SET_ATTR_TO_TILING(opacity_dim, int32_t, 7);
    SET_ATTR_TO_TILING(conics_dim, int32_t, 8);
    SET_ATTR_TO_TILING(lb_sched_dim, int32_t, 9);
    SET_ATTR_TO_TILING(vector_core_num, int32_t, 10);
    if (vector_core_num <= 0 || vector_core_num % 2 != 0 ||
        static_cast<uint32_t>(vector_core_num / 2) > ascendcPlatform.GetCoreNumAic()) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(vector_core_num / 2);
    SET_ATTR_TO_TILING(cal_pixel, int32_t, 11);
    SET_ATTR_TO_TILING(weight_background, float, 12);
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
    GET_ATTR_BY_IDX(tile_size, int32_t, 4);
    GET_ATTR_BY_IDX(color_dims, int32_t, 5);
    GET_ATTR_BY_IDX(total_gauss_all_tiles, int32_t, 6);
    GET_ATTR_BY_IDX(opacity_dim, int32_t, 7);
    GET_ATTR_BY_IDX(conics_dim, int32_t, 8);
    GET_ATTR_BY_IDX(lb_sched_dim, int32_t, 9);
    GET_ATTR_BY_IDX(vector_core_num, int32_t, 10);
    GET_ATTR_BY_IDX(cal_pixel, int32_t, 11);
    GET_ATTR_BY_IDX(weight_background, float, 12);
    gert::Shape* sort_gather_gauss_idx_shape = context->GetOutputShape(0);
    sort_gather_gauss_idx_shape->AppendDim(batch_size);
    sort_gather_gauss_idx_shape->AppendDim(camera_num);
    sort_gather_gauss_idx_shape->AppendDim(total_gauss_all_tiles);
    gert::Shape* tile_gs_num_shape = context->GetOutputShape(1);
    tile_gs_num_shape->AppendDim(batch_size);
    tile_gs_num_shape->AppendDim(camera_num);
    tile_gs_num_shape->AppendDim(num_tile);
    gert::Shape* tile_gs_start_pos_shape = context->GetOutputShape(2);
    tile_gs_start_pos_shape->AppendDim(batch_size);
    tile_gs_start_pos_shape->AppendDim(camera_num);
    tile_gs_start_pos_shape->AppendDim(num_tile);
    gert::Shape* unnorm_render_result_shape = context->GetOutputShape(3);
    unnorm_render_result_shape->AppendDim(batch_size);
    unnorm_render_result_shape->AppendDim(camera_num);
    unnorm_render_result_shape->AppendDim(num_tile);
    unnorm_render_result_shape->AppendDim(tile_size);
    unnorm_render_result_shape->AppendDim(cal_pixel);
    gert::Shape* render_result_shape = context->GetOutputShape(4);
    render_result_shape->AppendDim(batch_size);
    render_result_shape->AppendDim(camera_num);
    render_result_shape->AppendDim(num_tile);
    render_result_shape->AppendDim(4);
    render_result_shape->AppendDim(cal_pixel);
    gert::Shape* render_weight_shape = context->GetOutputShape(5);
    render_weight_shape->AppendDim(batch_size);
    render_weight_shape->AppendDim(camera_num);
    render_weight_shape->AppendDim(num_tile);
    render_weight_shape->AppendDim(opacity_dim);
    render_weight_shape->AppendDim(cal_pixel);
    gert::Shape* render_alpha_shape = context->GetOutputShape(6);
    render_alpha_shape->AppendDim(batch_size);
    render_alpha_shape->AppendDim(camera_num);
    render_alpha_shape->AppendDim(num_tile);
    render_alpha_shape->AppendDim(opacity_dim);
    render_alpha_shape->AppendDim(cal_pixel);
    gert::Shape* gs_duplicated_features_shape = context->GetOutputShape(7);
    gs_duplicated_features_shape->AppendDim(batch_size);
    gs_duplicated_features_shape->AppendDim(camera_num);
    gs_duplicated_features_shape->AppendDim(6);
    gs_duplicated_features_shape->AppendDim(total_gauss_all_tiles);
    gert::Shape* gs_duplicated_rgbd_shape = context->GetOutputShape(8);
    gs_duplicated_rgbd_shape->AppendDim(batch_size);
    gs_duplicated_rgbd_shape->AppendDim(camera_num);
    gs_duplicated_rgbd_shape->AppendDim(5);
    gs_duplicated_rgbd_shape->AppendDim(total_gauss_all_tiles);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_INT32);
    context->SetOutputDataType(2, ge::DT_INT32);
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
class CubeBasedSplattingCube : public OpDef {
public:
    explicit CubeBasedSplattingCube(const char* name) : OpDef(name)
    {
        this->Input("means2d")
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
        this->Input("conics")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("colors")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("depths")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sort_gather_tilekey_depth")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("unsort_gather_gauss_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sort_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("lb_sched")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("tile_grid")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bg_color")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("sort_gather_gauss_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("tile_gs_num")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("tile_gs_start_pos")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("unnorm_render_result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("render_result")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("render_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("render_alpha")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("gs_duplicated_features")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("gs_duplicated_rgbd")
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
        this->Attr("tile_size")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("color_dims")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("total_gauss_all_tiles")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("opacity_dim")
            .AttrType(REQUIRED)
            .Int(0);
        this->Attr("conics_dim")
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
        this->Attr("weight_background")
            .AttrType(REQUIRED)
            .Float(0);
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(CubeBasedSplattingCube);
}
