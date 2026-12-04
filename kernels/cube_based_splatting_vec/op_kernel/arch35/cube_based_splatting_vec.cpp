/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"
#include "lib/matmul_intf.h"
#include "simt_api/device_functions.h"

using namespace AscendC;
using namespace MicroAPI;
using namespace std;

constexpr uint32_t MEANS2D_TAIL_DIM = 2;
constexpr uint32_t CONICS_TAIL_DIM = 3;
constexpr uint32_t COVARS2D_TAIL_DIM = 3;
constexpr uint32_t COLOR_TAIL_DIM = 3;
constexpr uint32_t TILE_GRID_TAIL_DIM = 2;
constexpr uint32_t INPUT_BUFFER_NUM = 10;
constexpr uint32_t COMPUTE_BUFFER_NUM = 7;
constexpr uint32_t COMPARE_BUFFER_NUM = 2;

constexpr uint32_t ALIGN_VALUE = 64;
constexpr int32_t MAX_NUM_TILE_PER_CORE = 1024;
constexpr int32_t FLOAT_SIZE = 4;
constexpr int32_t ONE_VALUE = 1;
constexpr int32_t ZERO_VALUE = 0;

constexpr uint32_t GATHER_MASK_LENGTH = 2048;
constexpr uint32_t BLOCK_NUM = 56;
constexpr uint32_t GATHER_NUM = 6;
constexpr uint32_t THREAD_COUNT = 1024;
constexpr float ZERO_FLOAT_VALUE = 0.0f;
constexpr float ONE_FLOAT_VALUE = 1.0f;
constexpr float TWO_FLOAT_VALUE = 2.0f;
constexpr float SQRT2 = 1.414214f;
constexpr float LN2 = 0.69314718055f;
constexpr float LN2_POWER = 0.69314718055f * 8.0f;
constexpr float DELTA_COEFF = 4.0f;
constexpr float THETA_PROJ = 0.0000001f;

#define Ceil8(num) (static_cast<uint32_t>(((num) + 7) & ~uint64_t(7)))
#define Ceil16(num) (static_cast<uint32_t>(((num) + 15) & ~uint64_t(15)))
#define Ceil32(num) (static_cast<uint32_t>(((num) + 31) & ~uint64_t(31)))
#define Ceil64(num) (static_cast<uint32_t>(((num) + 63) & ~uint64_t(63)))

__simt_callee__ __aicore__ __attribute__ ((always_inline)) inline bool BlockContainsCenter(float pixMinx, float pixMiny, float pixMaxx, float pixMaxy, float pointX, float pointY)
{
    return ((pointX >= pixMinx) && (pointX <= pixMaxx) && (pointY >= pixMiny) && (pointY <= pixMaxy));
}

__simt_callee__ __aicore__ __attribute__ ((always_inline)) inline bool SegmentIntersectEllipse(float a, float b, float c, float d, float l, float r)
{
    float delta = b * b - 4.0f * a * c;
    float t1 = (l - d) * (2.0f * a) + b;
    float t2 = (r - d) * (2.0f * a) + b;
    return delta >= 0.0f && (t1 <= 0.0f || t1 * t1 <= delta) && (t2 >= 0.0f || t2 * t2 <= delta);
}

__simt_callee__ __aicore__ __attribute__ ((always_inline)) inline bool BlockIntersectEllipse(float pixMinx, float pixMiny, float pixMaxx, float pixMaxy, float pointX, float pointY, float conicX, float conicY, float conicZ, float power)
{
    float dx, dy;
    dx = (pointX * 2.0f < pixMinx + pixMaxx) ? (pointX - pixMinx) : (pointX - pixMaxx);
    dy = (pointY * 2.0f < pixMiny + pixMaxy) ? (pointY - pixMiny) : (pointY - pixMaxy);

    bool segIntersectFlag1 = SegmentIntersectEllipse(conicZ, -2.0f * conicY * dx, conicX * dx * dx - 2.0f * power, pointY, pixMiny, pixMaxy);
    bool segIntersectFlag2 = SegmentIntersectEllipse(conicX, -2.0f * conicY * dy, conicZ * dy * dy - 2.0f * power, pointX, pixMinx, pixMaxx);
    return segIntersectFlag1 || segIntersectFlag2;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_COUNT) inline void GatherGaussAttr(__gm__ float *gatherResultPtr, __gm__ float *means2dPtr, __gm__ float *conicsPtr, __gm__ float *depthsPtr, __gm__ int32_t *unsortGatherTilekeyDepthPtr, __gm__ int32_t *unsortGatherGaussIdxPtr, __gm__ int32_t *tilesPerGaussCumsumPtr, float tileSize, uint32_t gaussNum, uint32_t gridXInt, uint32_t threadLoop, uint64_t gatherBlockStartAddr, uint32_t bcOffset, uint64_t baseCopyIndex, uint64_t maxThreadCount)
    {
        int idx = threadIdx.x;
        for (uint32_t threadLoopIdx = 0; threadLoopIdx < threadLoop; threadLoopIdx++) {
            if (threadLoopIdx * THREAD_COUNT + idx >= maxThreadCount) return;
            int32_t gaussTileOffsetIdx = gatherBlockStartAddr + threadLoopIdx * THREAD_COUNT + idx;

            int32_t gaussIdx = static_cast<int32_t>(gatherResultPtr[gaussTileOffsetIdx + baseCopyIndex * GATHER_NUM]);
            int32_t rectMinX = static_cast<int32_t>(gatherResultPtr[gaussNum + gaussTileOffsetIdx + baseCopyIndex * GATHER_NUM]);
            int32_t rectMinY = static_cast<int32_t>(gatherResultPtr[gaussNum * 2 + gaussTileOffsetIdx + baseCopyIndex * GATHER_NUM]);
            int32_t rectMaxX = static_cast<int32_t>(gatherResultPtr[gaussNum * 3 + gaussTileOffsetIdx + baseCopyIndex * GATHER_NUM]);
            int32_t rectMaxY = static_cast<int32_t>(gatherResultPtr[gaussNum * 4 + gaussTileOffsetIdx + baseCopyIndex * GATHER_NUM]);
            float power = gatherResultPtr[gaussNum * 5 + gaussTileOffsetIdx + baseCopyIndex * GATHER_NUM];

            float pointX = means2dPtr[baseCopyIndex * 2 + gaussIdx];
            float pointY = means2dPtr[baseCopyIndex * 2 + gaussIdx + gaussNum];

            float conicX = conicsPtr[baseCopyIndex * 3 + gaussIdx];
            float conicY = conicsPtr[baseCopyIndex * 3 + gaussIdx + gaussNum];
            float conicZ = conicsPtr[baseCopyIndex * 3 + gaussIdx + gaussNum * 2];

            // int32_t depth = (__float_as_int(depthsPtr[baseCopyIndex + gaussIdx])) & 0xFFFF;

            int32_t gaussTileOffset = (gaussTileOffsetIdx == 0) ? 0 : tilesPerGaussCumsumPtr[gaussTileOffsetIdx - 1 + baseCopyIndex];
            int32_t rectCurPoint = 0;

            for (int32_t yCur = rectMinY; yCur < rectMaxY; yCur++) {
                for (int32_t xCur = rectMinX; xCur < rectMaxX; xCur++) {
                    float pixMinx = xCur * tileSize;
                    float pixMiny = yCur * tileSize;
                    float pixMaxx = pixMinx + tileSize - 1;
                    float pixMaxy = pixMiny + tileSize - 1;

                    bool containCenterFlag = BlockContainsCenter(pixMinx, pixMiny, pixMaxx, pixMaxy, pointX, pointY);
                    bool intersectEllipseFlag = BlockIntersectEllipse(pixMinx, pixMiny, pixMaxx, pixMaxy, pointX, pointY, conicX, conicY, conicZ, power);
                    bool validFlag = containCenterFlag || intersectEllipseFlag;
                    // int32_t tilekey = (yCur * gridXInt + xCur) & 0xFFFF;
                    // if (validFlag) {
                    //     unsortGatherTilekeyDepthPtr[gaussTileOffset + rectCurPoint + bcOffset] = (tileKey << 16) | depth;
                    // } else {
                    //     unsortGatherGaussIdxPtr[gaussTileOffset + rectCurPoint + bcOffset] = -1;
                    // }
                    if (validFlag) {
                        unsortGatherTilekeyDepthPtr[gaussTileOffset + rectCurPoint + bcOffset] = yCur * gridXInt + xCur;
                    } else {
                        unsortGatherTilekeyDepthPtr[gaussTileOffset + rectCurPoint + bcOffset] = -1;
                    }
                    unsortGatherGaussIdxPtr[gaussTileOffset + rectCurPoint + bcOffset] = gaussIdx;
                    rectCurPoint++;
                }
            }
        }
    }

class CubeBasedSplattingVec {
public:
    __aicore__ inline CubeBasedSplattingVec()
    {}

    __aicore__ inline void GetTilingData(const CubeBasedSplattingVecTilingData *tiling_data)
    {
        blockDim = tiling_data->blockDim;
        taskNumPerLoop = tiling_data->taskNumPerLoop;
        numTile = tiling_data->numTile;
        batchSize = tiling_data->batchSize;
        cameraNum = tiling_data->cameraNum;
        gaussNum = tiling_data->gaussNum;
        tileSize = static_cast<float>(tiling_data->tileSize);
        imageWidth = static_cast<float>(tiling_data->imageWidth);
        imageHeight = static_cast<float>(tiling_data->imageHeight);
        ubTotalSize = tiling_data->ubTotalSize;
        totalGaussPerTiles = tiling_data->totalGaussPerTiles;
    }

    __aicore__ inline void PreInit(const CubeBasedSplattingVecTilingData *tiling_data)
    {
        ASSERT(blockDim != 0 && "Block Dim can not be Zero!");
        this->blockIndex = GetBlockIdx();
        GetTilingData(tiling_data);
        gatherStartIndex = 0;
    }

    __aicore__ inline void GlobalBufferInit(
                                GM_ADDR means2d, GM_ADDR conics, GM_ADDR depths, \
                                GM_ADDR cnt, GM_ADDR gather_result, \
                                GM_ADDR tiles_per_gauss_cumsum, GM_ADDR gather_valid_guass, \
                                GM_ADDR unsort_gather_tilekey_depth, GM_ADDR unsort_gather_gauss_idx)
    {
        uint64_t baseGaussSize = batchSize * cameraNum * gaussNum;

        means2dGM.SetGlobalBuffer((__gm__ DTYPE_MEANS2D *)means2d, baseGaussSize * MEANS2D_TAIL_DIM);
        conicsGM.SetGlobalBuffer((__gm__ DTYPE_CONICS *)conics, baseGaussSize * CONICS_TAIL_DIM);
        depthsGM.SetGlobalBuffer((__gm__ DTYPE_CONICS *)depths, baseGaussSize);
        cntGM.SetGlobalBuffer((__gm__ DTYPE_CNT *)cnt, batchSize * cameraNum);
        gatherresultGM.SetGlobalBuffer((__gm__ float *)gather_result, batchSize * cameraNum * gaussNum * GATHER_NUM);
        gatherValidGaussGM.SetGlobalBuffer((__gm__ int32_t *)gather_valid_guass, batchSize * cameraNum * blockDim);
        tilesPerGaussCumsumGM.SetGlobalBuffer((__gm__ int32_t *)tiles_per_gauss_cumsum, batchSize * cameraNum * gaussNum);
        unsortGatherIndexGM.SetGlobalBuffer((__gm__ int32_t *)unsort_gather_tilekey_depth, batchSize * cameraNum * totalGaussPerTiles);
        unsortGatherResultGM.SetGlobalBuffer((__gm__ int32_t *)unsort_gather_gauss_idx, batchSize * cameraNum * totalGaussPerTiles);
    }

    __aicore__ inline void Init(GM_ADDR means2d, GM_ADDR conics, GM_ADDR depths, GM_ADDR cnt, \
                                GM_ADDR gather_result, GM_ADDR tiles_per_gauss_cumsum, GM_ADDR gather_valid_guass, \
                                GM_ADDR unsort_gather_tilekey_depth, GM_ADDR unsort_gather_gauss_idx, \
                                const CubeBasedSplattingVecTilingData *tiling_data, TPipe* pipe)
    {
        PreInit(tiling_data);
        GlobalBufferInit(means2d, conics, depths, cnt, \
                         gather_result, tiles_per_gauss_cumsum, gather_valid_guass, \
                         unsort_gather_tilekey_depth, unsort_gather_gauss_idx);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
            for (uint32_t cameraIdx = 0; cameraIdx < cameraNum; cameraIdx++) {
                ComputingForSingleTileStage(batchIdx, cameraIdx);
            }
        }
    }

    __aicore__ inline bool GetCurGaussNumPerCore(uint32_t batchIdx, uint32_t cameraIdx)
    {
        // 获取当前core对应的高斯球任务数, 并根据task数量, 确定循环次数, 高斯球开始的位置.
        uint32_t totalGaussNum, alignedGaussNum;
        totalGaussNum = cntGM.GetValue(batchIdx * cameraNum + cameraIdx);

        uint32_t taskNumPerScore = (totalGaussNum / blockDim);
        uint32_t taskNumPerLcore = taskNumPerScore + 1;
        uint32_t numScore = (blockDim * taskNumPerLcore - totalGaussNum);
        uint32_t numLcore = blockDim - numScore;
        if (this->blockIndex >= (numScore + numLcore)) {
            return false;
        }

        if (this->blockIndex < numLcore) {
            taskNumPerCore = taskNumPerLcore;
            taskStartIndex = this->blockIndex * taskNumPerCore;
        } else {
            taskNumPerCore = taskNumPerScore;
            taskStartIndex = numLcore * taskNumPerLcore + (this->blockIndex - numLcore) * taskNumPerCore;
        }
        gatherBlockStartAddr = taskStartIndex;

        taskLoop = static_cast<int32_t>((taskNumPerCore + taskNumPerLoop - 1) / taskNumPerLoop);
        return true;
    }

    __aicore__ inline void ComputingForSingleTileStage(uint32_t batchIdx, uint32_t cameraIdx)
    {
        continueFlag = GetCurGaussNumPerCore(batchIdx, cameraIdx);
        if (!continueFlag) return;

        // 根据gatherStartIndex, 确定线程数和循环次数.
        gatherStartIndex = gatherValidGaussGM.GetValue(batchIdx * cameraNum * blockDim + cameraIdx * blockDim + this->blockIndex);
        uint64_t baseCopyIndex = batchIdx * cameraNum * gaussNum + cameraIdx * gaussNum;
        uint32_t threadLoop = (gatherStartIndex <= THREAD_COUNT) ? 1 : ((gatherStartIndex + (THREAD_COUNT - ONE_VALUE)) / THREAD_COUNT);
        GatherGaussAttributes(batchIdx, cameraIdx, threadLoop);
    }

    __aicore__ inline void GatherGaussAttributes(uint32_t batchIdx, uint32_t cameraIdx, uint32_t threadLoop)
    {
        __gm__ int32_t* tilesPerGaussCumsumPtr = (__gm__ int32_t*)tilesPerGaussCumsumGM.GetPhyAddr();
        __gm__ float* gatherResultPtr = (__gm__ float*)gatherresultGM.GetPhyAddr();

        __gm__ float* means2dPtr = (__gm__ float*)means2dGM.GetPhyAddr();
        __gm__ float* conicsPtr = (__gm__ float*)conicsGM.GetPhyAddr();
        __gm__ float* depthsPtr = (__gm__ float*)depthsGM.GetPhyAddr();

        __gm__ int32_t* unsortGatherTilekeyDepthPtr = (__gm__ int32_t*)unsortGatherIndexGM.GetPhyAddr();
        __gm__ int32_t* unsortGatherGaussIdxPtr = (__gm__ int32_t*)unsortGatherResultGM.GetPhyAddr();

        uint32_t gridXInt = (imageWidth + tileSize - 1) / tileSize;
        uint32_t tileGsNumIndex = batchIdx * cameraNum * numTile + cameraIdx * numTile;
        uint32_t validGaussNumCountIndex = batchIdx * cameraNum * blockDim * numTile + cameraIdx * blockDim * numTile + this->blockIndex * numTile;
        uint32_t bcOffset = batchIdx * cameraNum * totalGaussPerTiles + cameraIdx * totalGaussPerTiles;
        uint64_t baseCopyIndex = batchIdx * cameraNum * gaussNum + cameraIdx * gaussNum;

        Simt::VF_CALL<GatherGaussAttr>(Simt::Dim3(THREAD_COUNT), (__gm__ float *)gatherResultPtr, (__gm__ float *)means2dPtr, (__gm__ float *)conicsPtr, (__gm__ float *)depthsPtr, (__gm__ int32_t *)unsortGatherTilekeyDepthPtr, (__gm__ int32_t *)unsortGatherGaussIdxPtr, (__gm__ int32_t *)tilesPerGaussCumsumPtr, static_cast<float>(tileSize), gaussNum, gridXInt, threadLoop, gatherBlockStartAddr, bcOffset, baseCopyIndex, gatherStartIndex);
    }

private:
    TPipe *_pipe;

    GlobalTensor<DTYPE_MEANS2D> means2dGM;
    GlobalTensor<DTYPE_CNT> cntGM;
    GlobalTensor<DTYPE_CONICS> conicsGM;
    GlobalTensor<float> depthsGM;
    GlobalTensor<float> gatherresultGM;
    GlobalTensor<int32_t> tilesPerGaussCumsumGM;
    GlobalTensor<int32_t> gatherValidGaussGM;
    GlobalTensor<int32_t> unsortGatherIndexGM;
    GlobalTensor<int32_t> unsortGatherResultGM;

    float imageWidth, imageHeight, tileSize;
    uint32_t batchSize, cameraNum, gaussNum, tailNum;
    uint32_t taskNumPerCore, taskNumPerScore, taskNumPerLcore, numScore, numLcore, blockDim;
    uint32_t taskNumPerLoop, taskStartIndex, taskLoop, numTile;
    uint64_t blockIndex, ubTotalSize, gatherStartIndex, gatherBlockStartAddr;
    uint64_t totalGaussPerTiles;
    bool continueFlag;
};

extern "C" __global__ __aicore__ void cube_based_splatting_vec(GM_ADDR means2d, GM_ADDR conics, GM_ADDR depths, \
                                                               GM_ADDR cnt, GM_ADDR gather_result, \
                                                               GM_ADDR tiles_per_gauss_cumsum, \
                                                               GM_ADDR gather_valid_guass, \
                                                               GM_ADDR unsort_gather_tilekey_depth, \
                                                               GM_ADDR unsort_gather_gauss_idx, \
                                                               GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tiling_data, tiling);

    if (TILING_KEY_IS(1)) {
        CubeBasedSplattingVec op;
        op.Init(
            means2d, conics, depths, cnt, gather_result, tiles_per_gauss_cumsum, gather_valid_guass, \
            unsort_gather_tilekey_depth, unsort_gather_gauss_idx, &tiling_data, &pipe
        );
        op.Process();
    }
}