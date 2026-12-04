#include "cube_based_splatting_vec_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <cmath>

// /**
//   * @brief  Generate matmul tiling.
//   * @param  socVersion: Platform socversion.
//   * @param  tilingBuf data buffer.
//   */

namespace {
const uint32_t MEANS2D_PTR_INDEX = 0;
const uint32_t OPACITY_PTR_INDEX = 1;
const uint32_t CONICS_PTR_INDEX = 2;
const uint32_t COVARS2D_PTR_INDEX = 3;
const uint32_t CNT_PTR_INDEX = 4;
const uint32_t TILE_GRID_PTR_INDEX = 5;

const uint32_t BATCH_SIZE_INDEX = 0;
const uint32_t CAMERA_NUM_INDEX = 1;
const uint32_t GAUSS_NUM_INDEX = 3;
const uint32_t IMAGE_WIDTH_INDEX = 0;
const uint32_t IMAGE_HEIGHT_INDEX = 1;
const uint32_t TILE_SIZE_INDEX = 2;
const uint32_t TILE_NUM_INDEX = 3;
const uint32_t TOTAL_GAUSS_PER_TILES_INDEX = 4;
const uint32_t ALIGN_VALUE = 64;
const uint32_t THREAD_COUNT = 1024;

const uint32_t TASK_BUFFER_NUM = 19;
const int32_t FLOAT_SIZE = 4;
const float UB_RATIO = 0.5;
}

namespace optiling {
static ge::graphStatus TilingForCubeBasedSplattingVec(gert::TilingContext* context)
{
    CubeBasedSplattingVecTilingData tiling;
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto means2dShape = context->GetInputShape(MEANS2D_PTR_INDEX);
    auto opacityShape = context->GetInputShape(OPACITY_PTR_INDEX);
    auto conicsShape = context->GetInputShape(CONICS_PTR_INDEX);
    auto covars2dShape = context->GetInputShape(COVARS2D_PTR_INDEX);
    auto cntShape = context->GetInputShape(CNT_PTR_INDEX);
    if (means2dShape == nullptr || opacityShape == nullptr || conicsShape == nullptr || covars2dShape == nullptr || cntShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint32_t batchSize = opacityShape->GetStorageShape().GetDim(BATCH_SIZE_INDEX);
    uint32_t cameraNum = opacityShape->GetStorageShape().GetDim(CAMERA_NUM_INDEX);
    uint32_t gaussNum = opacityShape->GetStorageShape().GetDim(GAUSS_NUM_INDEX);

    auto attrsPtr = context->GetAttrs();
    if (attrsPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto imageWidth = *(attrsPtr->GetAttrPointer<uint32_t>(IMAGE_WIDTH_INDEX));
    auto imageHeight = *(attrsPtr->GetAttrPointer<uint32_t>(IMAGE_HEIGHT_INDEX));
    auto tileSize = *(attrsPtr->GetAttrPointer<uint32_t>(TILE_SIZE_INDEX));
    auto numTile = *(attrsPtr->GetAttrPointer<uint32_t>(TILE_NUM_INDEX));
    uint64_t totalGaussPerTiles = *(attrsPtr->GetAttrPointer<uint32_t>(TOTAL_GAUSS_PER_TILES_INDEX));

    auto platform = context->GetPlatformInfo();
    if (platform == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = platform_ascendc::PlatformAscendC(platform);
    uint64_t ubTotalSize;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubTotalSize);
    uint32_t blockDim = platformInfo.GetCoreNumAiv();
    if (blockDim == 0) {
        return ge::GRAPH_FAILED;
    }

    // 确定单核上的高斯球循环次数，避免ub溢出，向上对齐到32B，方便进行搬运。
    uint32_t taskNumPerLoop = static_cast<int32_t>((ubTotalSize * UB_RATIO) / (TASK_BUFFER_NUM * FLOAT_SIZE));
    taskNumPerLoop = static_cast<int32_t>((taskNumPerLoop + ALIGN_VALUE - 1) / ALIGN_VALUE * ALIGN_VALUE);

    tiling.set_numTile(numTile);
    tiling.set_batchSize(batchSize);
    tiling.set_cameraNum(cameraNum);
    tiling.set_gaussNum(gaussNum);
    tiling.set_taskNumPerLoop(taskNumPerLoop);
    tiling.set_blockDim(blockDim);
    tiling.set_ubTotalSize(ubTotalSize);
    tiling.set_imageWidth(imageWidth);
    tiling.set_imageHeight(imageHeight);
    tiling.set_tileSize(tileSize);
    tiling.set_totalGaussPerTiles(totalGaussPerTiles);

    // TODO: 如果使用负载均衡，从 schedule tensor 中读取每个核心的起始和终止 tileId
    // 并设置到 tiling.set_vecStartTileId() 和 tiling.set_vecEndTileId()

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(blockDim);
    context->SetLocalMemorySize(64 * 1024);
    context->SetTilingKey(1);
    size_t systemWorkspaceSize = platformInfo.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = systemWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape* means2dShape = context->GetInputShape(MEANS2D_PTR_INDEX);
    const gert::Shape* cntShape = context->GetInputShape(CNT_PTR_INDEX);
    const gert::Shape* opacityShape = context->GetInputShape(OPACITY_PTR_INDEX);
    const gert::Shape* conicsShape = context->GetInputShape(CONICS_PTR_INDEX);
    const gert::Shape* covars2dShape = context->GetInputShape(COVARS2D_PTR_INDEX);
    if (means2dShape == nullptr || cntShape == nullptr || opacityShape == nullptr || conicsShape == nullptr || covars2dShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class CubeBasedSplattingVec : public OpDef {
public:
    explicit CubeBasedSplattingVec(const char* name) : OpDef(name)
    {
        this->Input("means2d")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("conics")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("depths")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cnt")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gather_result")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("tiles_per_gauss_cumsum")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gather_valid_guass")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("unsort_gather_tilekey_depth")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("unsort_gather_gauss_idx")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("image_width").Int();
        this->Attr("image_height").Int();
        this->Attr("tile_size").Int();
        this->Attr("tile_num").Int();
        this->Attr("total_gauss_per_tiles").Int();
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingForCubeBasedSplattingVec);
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(CubeBasedSplattingVec);
}