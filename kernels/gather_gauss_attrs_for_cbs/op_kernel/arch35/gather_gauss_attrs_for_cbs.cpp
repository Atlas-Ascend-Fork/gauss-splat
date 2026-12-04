/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"
#include "lib/matmul_intf.h"

using namespace AscendC;
using namespace MicroAPI;
using namespace std;

constexpr uint32_t MEANS2D_TAIL_DIM = 2;
constexpr uint32_t CONICS_TAIL_DIM = 3;
constexpr uint32_t COVARS2D_TAIL_DIM = 3;
constexpr uint32_t COLOR_TAIL_DIM = 3;
constexpr uint32_t TILE_GRID_TAIL_DIM = 2;
constexpr uint32_t INPUT_BUFFER_NUM = 11;
constexpr uint32_t COMPUTE_BUFFER_NUM = 7;
constexpr uint32_t COMPARE_BUFFER_NUM = 2;

constexpr uint32_t ALIGN_VALUE = 64;
constexpr int32_t MAX_NUM_TILE_PER_CORE = 1024;
constexpr int32_t FLOAT_SIZE = 4;
constexpr int32_t ONE_VALUE = 1;
constexpr int32_t ZERO_VALUE = 0;

constexpr uint32_t BLOCK_NUM = 56;
constexpr uint32_t GATHER_NUM = 6;
constexpr float ZERO_FLOAT_VALUE = 0.0f;
constexpr float ONE_FLOAT_VALUE = 1.0f;
constexpr float SQRT2 = 1.414214f;
constexpr float LN2 = 0.69314718055f;
// constexpr float LN2_POWER = 5.54f;
constexpr float LN2_POWER = 2.19f;

const float C0 = -0.176f;         // 一阶多项式系数 (c0)
const float C1 = 0.773f;          // 一阶多项式系数 (c1)
const float POLY_A = 0.3525f;     // 一阶多项式一次项系数
const float POLY_B = 0.7729f;     // 一阶多项式常数项系数
const float EPS = 1.0f / 255.0f;  // 截断阈值 (ALPHA_THRESHOLD)
const float EXTENT_MAX = 3.33f;   // 最大extent (论文推荐值)
const float SQRT2_VAL = 1.414214f;

#define Ceil8(num) (static_cast<uint32_t>(((num) + 7) & ~uint64_t(7)))
#define Ceil16(num) (static_cast<uint32_t>(((num) + 15) & ~uint64_t(15)))
#define Ceil32(num) (static_cast<uint32_t>(((num) + 31) & ~uint64_t(31)))
#define Ceil64(num) (static_cast<uint32_t>(((num) + 63) & ~uint64_t(63)))

class GatherGaussAttrsForCbs {
public:
    __aicore__ inline GatherGaussAttrsForCbs()
    {}

    __aicore__ inline void GetTilingData(const GatherGaussAttrsForCbsTilingData *tiling_data)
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
        usePolynomial = tiling_data->usePolynomial != 0;
        useTighterCulling = tiling_data->useTighterCulling != 0;
        useTightestCulling = tiling_data->useTightestCulling != 0;
    }

    __aicore__ inline void PreInit(const GatherGaussAttrsForCbsTilingData *tiling_data)
    {
        ASSERT(blockDim != 0 && "Block Dim can not be Zero!");
        this->blockIndex = GetBlockIdx();
        GetTilingData(tiling_data);
        gatherStartIndex = 0;
    }

    __aicore__ inline void GlobalBufferInit(
                                GM_ADDR means2d, GM_ADDR opacity, GM_ADDR covars2d, \
                                GM_ADDR cnt, GM_ADDR gather_result, GM_ADDR tiles_per_gauss, GM_ADDR gather_valid_guass)
    {
        uint64_t baseGaussSize = batchSize * cameraNum * gaussNum;

        means2dGM.SetGlobalBuffer((__gm__ DTYPE_MEANS2D *)means2d, baseGaussSize * MEANS2D_TAIL_DIM);
        opacityGM.SetGlobalBuffer((__gm__ DTYPE_OPACITY *)opacity, baseGaussSize);
        covars2dGM.SetGlobalBuffer((__gm__ DTYPE_COVARS2D *)covars2d, baseGaussSize * COVARS2D_TAIL_DIM);
        cntGM.SetGlobalBuffer((__gm__ DTYPE_CNT *)cnt, batchSize * cameraNum);
        gatherresultGM.SetGlobalBuffer((__gm__ float *)gather_result, batchSize * cameraNum * gaussNum * GATHER_NUM);
        tilesPerGaussGM.SetGlobalBuffer((__gm__ float *)tiles_per_gauss, batchSize * cameraNum * gaussNum);
        gatherValidGaussGM.SetGlobalBuffer((__gm__ int32_t *)gather_valid_guass, batchSize * cameraNum * blockDim);
    }

    __aicore__ inline void LocalBufferInit(TPipe* pipe)
    {
        uint64_t baseBufferSize = taskNumPerLoop * FLOAT_SIZE;
        this->_pipe = pipe;
        this->_pipe->InitBuffer(InputTensorBuffer, baseBufferSize * INPUT_BUFFER_NUM);
        this->_pipe->InitBuffer(MaskTensorBuffer, baseBufferSize);
        this->_pipe->InitBuffer(ComputingTensorBuffer, baseBufferSize * COMPUTE_BUFFER_NUM);
        this->_pipe->InitBuffer(CompareTensorBuffer, taskNumPerLoop * COMPARE_BUFFER_NUM);
        this->_pipe->InitBuffer(GatherIndexTensorBuffer, baseBufferSize);

        InputTensor = InputTensorBuffer.Get<DTYPE_MEANS2D>();
        MaskTensor = MaskTensorBuffer.Get<float>();
        CompareTensor = CompareTensorBuffer.Get<uint8_t>();
        ComputingTensor = ComputingTensorBuffer.Get<float>();
        GatherIndexTensor = GatherIndexTensorBuffer.Get<float>();
    }

    __aicore__ inline void Init(GM_ADDR means2d, GM_ADDR opacity, GM_ADDR covars2d, \
                                GM_ADDR cnt, GM_ADDR gather_result, GM_ADDR tiles_per_gauss, GM_ADDR gather_valid_guass, \
                                const GatherGaussAttrsForCbsTilingData *tiling_data, TPipe* pipe)
    {
        PreInit(tiling_data);
        GlobalBufferInit(means2d, opacity, covars2d, cnt, \
                         gather_result, tiles_per_gauss, gather_valid_guass);
        LocalBufferInit(pipe);
    }

    __aicore__ inline void Process()
    {
        for (uint32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
            for (uint32_t cameraIdx = 0; cameraIdx < cameraNum; cameraIdx++) {
                GatherGaussAttrs(batchIdx, cameraIdx);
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

    __aicore__ inline void GatherGaussAttrs(uint32_t batchIdx, uint32_t cameraIdx)
    {
        continueFlag = GetCurGaussNumPerCore(batchIdx, cameraIdx);
        if (!continueFlag) return;

        uint64_t rsvdGSCnt;
        uint64_t baseCopyIndex = batchIdx * cameraNum * gaussNum + cameraIdx * gaussNum;

        for (uint32_t taskLoopIndex = 0; taskLoopIndex < taskLoop; taskLoopIndex++) {
            uint64_t taskCopyIndex = taskStartIndex + taskLoopIndex * taskNumPerLoop;
            uint16_t dataCopyPadLength = (taskLoopIndex == taskLoop - 1) ? (taskNumPerCore - taskLoopIndex * taskNumPerLoop) * FLOAT_SIZE : taskNumPerLoop * FLOAT_SIZE;

            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            CopyInForRect(baseCopyIndex, taskCopyIndex, dataCopyPadLength);

            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            GetRect();

            rsvdGSCnt = GatherValidPoint(taskLoopIndex);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);

            CopyOutRect(batchIdx, cameraIdx, rsvdGSCnt);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        CopyOutGatherValidGauss(batchIdx, cameraIdx);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }

    __aicore__ inline void CopyOutGatherValidGauss(uint32_t batchIdx, uint32_t cameraIdx)
    {
        ComputingTensor.ReinterpretCast<int32_t>().SetValue(0, gatherStartIndex);
        DataCopyParams dataCopyParams{1, static_cast<uint16_t>(FLOAT_SIZE), 0, 0};
        DataCopyPad(gatherValidGaussGM[batchIdx * cameraNum * blockDim + cameraIdx * blockDim + this->blockIndex], ComputingTensor.ReinterpretCast<int32_t>(), dataCopyParams);
    }

    __aicore__ inline void CopyInForRect(uint64_t baseCopyinIndex, uint64_t taskCopyinIndex, uint16_t dataCopyPadLength)
    {
        DataCopyParams dataCopyParams{1, dataCopyPadLength, 0, 0};
        DataCopyPadParams dataCopyPadParams{false, 0, 0, 0};
        DataCopyPad(InputTensor, means2dGM[baseCopyinIndex * 2 + taskCopyinIndex], dataCopyParams, dataCopyPadParams);
        DataCopyPad(InputTensor[taskNumPerLoop], means2dGM[baseCopyinIndex * 2 + taskCopyinIndex + gaussNum], dataCopyParams, dataCopyPadParams);
        DataCopyPad(InputTensor[taskNumPerLoop * 2], opacityGM[baseCopyinIndex + taskCopyinIndex], dataCopyParams, dataCopyPadParams);
        DataCopyPad(InputTensor[taskNumPerLoop * 3], covars2dGM[baseCopyinIndex * 3 + taskCopyinIndex], dataCopyParams, dataCopyPadParams);
        DataCopyPad(InputTensor[taskNumPerLoop * 4], covars2dGM[baseCopyinIndex * 3 + taskCopyinIndex + gaussNum], dataCopyParams, dataCopyPadParams);
        DataCopyPad(InputTensor[taskNumPerLoop * 5], covars2dGM[baseCopyinIndex * 3 + taskCopyinIndex + gaussNum * 2], dataCopyParams, dataCopyPadParams);
    }

    __aicore__ inline void GetRect()
    {
        __ubuf__ float* means2dXPtr = (__ubuf__ float*)InputTensor.GetPhyAddr();
        __ubuf__ float* means2dYPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop].GetPhyAddr();
        __ubuf__ float* opacityPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 2].GetPhyAddr();
        __ubuf__ float* covars2dXPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 3].GetPhyAddr();
        __ubuf__ float* covars2dYPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 4].GetPhyAddr();
        __ubuf__ float* covars2dZPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 5].GetPhyAddr();
        __ubuf__ float* rectMinwPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 6].GetPhyAddr();
        __ubuf__ float* rectMinhPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 7].GetPhyAddr();
        __ubuf__ float* rectMaxwPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 8].GetPhyAddr();
        __ubuf__ float* rectMaxhPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 9].GetPhyAddr();
        __ubuf__ float* powerPtr = (__ubuf__ float*)InputTensor[taskNumPerLoop * 10].GetPhyAddr();
        __ubuf__ float* tileNumPerGaussPtr = (__ubuf__ float*)ComputingTensor.GetPhyAddr();

        int32_t gridXInt = (imageWidth + tileSize - 1) / tileSize;
        int32_t gridYInt = (imageHeight + tileSize - 1) / tileSize;
        float gridX = static_cast<float>(gridXInt);
        float gridY = static_cast<float>(gridYInt); // 后续放到tiling侧实现
        uint16_t repeatCount = (taskNumPerLoop + ALIGN_VALUE - 1) / ALIGN_VALUE;

        __VEC_SCOPE__ {
            AscendC::MicroAPI::RegTensor<float> widthReg;
            AscendC::MicroAPI::RegTensor<float> heightReg;
            AscendC::MicroAPI::RegTensor<float> powerReg;
            AscendC::MicroAPI::RegTensor<float> rectMinwReg;
            AscendC::MicroAPI::RegTensor<float> rectMaxwReg;
            AscendC::MicroAPI::RegTensor<float> rectMinhReg;
            AscendC::MicroAPI::RegTensor<float> rectMaxhReg;
            AscendC::MicroAPI::RegTensor<float> tempReg1;
            AscendC::MicroAPI::RegTensor<float> tempReg2;
            AscendC::MicroAPI::RegTensor<float> tempReg3;
            AscendC::MicroAPI::RegTensor<float> tempReg4;
            AscendC::MicroAPI::RegTensor<float> computeReg1;
            AscendC::MicroAPI::RegTensor<float> computeReg2;
            AscendC::MicroAPI::RegTensor<float> computeReg3;
            AscendC::MicroAPI::RegTensor<float> computeReg4;
            AscendC::MicroAPI::MaskReg maskReg = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::MaskReg compareReg = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
            for (uint16_t repeatIdx = 0; repeatIdx < repeatCount; repeatIdx++) {
                // 读取高斯属性
                AscendC::MicroAPI::DataCopy(tempReg1, opacityPtr + repeatIdx * ALIGN_VALUE);   // opacity (conic.w)
                AscendC::MicroAPI::DataCopy(tempReg3, covars2dXPtr + repeatIdx * ALIGN_VALUE); // cov.x
                AscendC::MicroAPI::DataCopy(tempReg4, covars2dYPtr + repeatIdx * ALIGN_VALUE); // cov.y
                AscendC::MicroAPI::DataCopy(tempReg2, covars2dZPtr + repeatIdx * ALIGN_VALUE); // cov.z
                
                // ==================== 根据三个条件分支计算 ====================
                // 条件1: USE_TIGHTER_CULLING - 是否使用多项式裁剪
                // 条件2: USE_TIGHTEST_CULLING - 是否使用per-gaussian动态阈值
                // 条件3: USE_POLYNOMIAL - 是否使用多项式核函数 (影响渲染阶段，此处主要是裁剪)
                
                if (useTighterCulling) {
                    // ====== USE_TIGHTER_CULLING=true: 使用多项式裁剪 ======
                    if (useTightestCulling) {
                        // 动态阈值: (POLY_B * opacity - EPS) / (POLY_A * opacity)
                        AscendC::MicroAPI::Muls(computeReg2, tempReg1, POLY_B, maskReg);
                        AscendC::MicroAPI::Adds(computeReg2, computeReg2, -EPS, maskReg);
                        AscendC::MicroAPI::Muls(computeReg4, tempReg1, POLY_A, maskReg);
                        AscendC::MicroAPI::Adds(computeReg4, computeReg4, 1e-8f, maskReg);
                        AscendC::MicroAPI::Div(powerReg, computeReg2, computeReg4, maskReg);
                    } else {
                        // 固定阈值: POLY_B / POLY_A
                        AscendC::MicroAPI::Duplicate(powerReg, POLY_B / POLY_A);
                    }
                    // extent = min(3.33, sqrt(2.0 * opacity_power_threshold))
                    AscendC::MicroAPI::Muls(computeReg2, powerReg, 2.0f, maskReg);
                    AscendC::MicroAPI::Sqrt(computeReg3, computeReg2, maskReg);
                    AscendC::MicroAPI::Duplicate(computeReg4, EXTENT_MAX);
                    AscendC::MicroAPI::Min(powerReg, computeReg3, computeReg4, maskReg);

                    // ==================== 计算 my_radius (特征值方法) ====================
                    // my_radius = 3 * sqrt(max(lambda1, lambda2))
                    // mid = (cov.x + cov.z) / 2
                    AscendC::MicroAPI::Add(computeReg2, tempReg3, tempReg2, maskReg);
                    AscendC::MicroAPI::Muls(computeReg2, computeReg2, 0.5f, maskReg);
                    // det = cov.x * cov.z - cov.y * cov.y
                    AscendC::MicroAPI::Mul(computeReg3, tempReg3, tempReg2, maskReg);
                    AscendC::MicroAPI::Mul(computeReg4, tempReg4, tempReg4, maskReg);
                    AscendC::MicroAPI::Sub(computeReg3, computeReg3, computeReg4, maskReg);
                    // mid^2 - det
                    AscendC::MicroAPI::Mul(computeReg4, computeReg2, computeReg2, maskReg);
                    AscendC::MicroAPI::Sub(computeReg4, computeReg4, computeReg3, maskReg);
                    // max(0.1f, mid^2 - det)
                    AscendC::MicroAPI::Maxs(computeReg4, computeReg4, 0.1f, maskReg);
                    // sqrt(max(0.1f, mid^2 - det))
                    AscendC::MicroAPI::Sqrt(computeReg3, computeReg4, maskReg);
                    // lambda1 = mid + sqrt(...), lambda2 = mid - sqrt(...)
                    AscendC::MicroAPI::Add(computeReg4, computeReg2, computeReg3, maskReg);
                    AscendC::MicroAPI::Sub(computeReg1, computeReg2, computeReg3, maskReg);
                    // max(lambda1, lambda2)
                    AscendC::MicroAPI::Max(computeReg4, computeReg4, computeReg1, maskReg);
                    // my_radius = 3 * sqrt(max(...))
                    AscendC::MicroAPI::Sqrt(computeReg4, computeReg4, maskReg);
                    AscendC::MicroAPI::Muls(computeReg1, computeReg4, 3.0f, maskReg);
                    
                    // ==================== 计算 extent * sqrt(cov) 并取min ====================
                    AscendC::MicroAPI::Sqrt(computeReg2, tempReg3, maskReg);
                    AscendC::MicroAPI::Sqrt(computeReg3, tempReg2, maskReg);
                    AscendC::MicroAPI::Mul(computeReg2, powerReg, computeReg2, maskReg);
                    AscendC::MicroAPI::Mul(computeReg3, powerReg, computeReg3, maskReg);
                    
                    // width = min(extent * sqrt(cov.x), my_radius), height同理
                    AscendC::MicroAPI::Min(widthReg, computeReg2, computeReg1, maskReg);
                    AscendC::MicroAPI::Min(heightReg, computeReg3, computeReg1, maskReg);
                } else {
                    // 使用flashgs裁剪策略
                    /*
                    flashgs:
                    log2_opacity = fast_lg2_f32(opacity);
                    power = ln2 * 8.0f + ln2 * log2_opacity;
                    width = (int)(1.414214f * fast_sqrt_f32(cov.x * power) + 1.0f);
                    height = (int)(1.414214f * fast_sqrt_f32(cov.z * power) + 1.0f);
                    */
                    AscendC::MicroAPI::Duplicate(widthReg, LN2);
                    AscendC::MicroAPI::Duplicate(heightReg, LN2_POWER);
                    AscendC::MicroAPI::Log2(powerReg, tempReg1, maskReg); // log2(opacity)
                    AscendC::MicroAPI::MulDstAdd(powerReg, widthReg, heightReg, maskReg); // log2(opacity) * ln2 + 2.19 -> power

                    AscendC::MicroAPI::Mul(tempReg1, powerReg, tempReg3, maskReg); // power * covx
                    AscendC::MicroAPI::Mul(tempReg2, powerReg, tempReg2, maskReg); // power * covz
                    AscendC::MicroAPI::Sqrt(tempReg3, tempReg1, maskReg); // sqrt(power * covx)
                    AscendC::MicroAPI::Sqrt(tempReg4, tempReg2, maskReg); // sqrt(power * covz)
                    AscendC::MicroAPI::Duplicate(tempReg1, SQRT2);
                    AscendC::MicroAPI::Duplicate(tempReg2, ONE_FLOAT_VALUE);
                    AscendC::MicroAPI::MulDstAdd(tempReg3, tempReg1, tempReg2, maskReg); // sqrt(power * covx) * 1.414f + 1.0f
                    AscendC::MicroAPI::MulDstAdd(tempReg4, tempReg1, tempReg2, maskReg); // sqrt(power * covz) * 1.414f + 1.0f
                    AscendC::MicroAPI::Truncate<float, AscendC::RoundMode::CAST_FLOOR, AscendC::MicroAPI::MaskMergeMode::ZEROING>(widthReg, tempReg3, maskReg); // int(sqrt(power * covx) * 1.414f + 1.0f) -> width
                    AscendC::MicroAPI::Truncate<float, AscendC::RoundMode::CAST_FLOOR, AscendC::MicroAPI::MaskMergeMode::ZEROING>(heightReg, tempReg4, maskReg); // int(sqrt(power * covz) * 1.414f + 1.0f) -> height
                }

                // 2. compute rectmin & rectmax
                /*
                flashgs:
                float p_w = 1.0f / (p_hom.w + 0.0000001f);
			    float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
                point_x = ((p_proj.x + 1.0) * W - 1.0) * 0.5
                point_y = ((p_proj.y + 1.0) * H - 1.0) * 0.5
                dim3 grid((W + block_x-1)/ block_x,(H +block_y-1)/ block_y，1);
                rect_min = {
                    min((int)(W + block_x-1) / block_x, max((int)0, (int)((point_x - width) / (float)block_x))),
                    min((int)(H + block_y-1) / block_y, max((int)0, (int)((point_y - height) / (float)block_y)))
                };
                rect_max = {
                    min((int)(W + block_x-1) / block_x, max((int)0, (int)((point_x + width) / (float)block_x) + 1)),
                    min((int)(H + block_y-1) / block_y, max((int)0, (int)((point_y + height) / (float)block_y) + 1))
                };
                */
                AscendC::MicroAPI::DataCopy(tempReg1, means2dXPtr + repeatIdx * ALIGN_VALUE); // meansx
                AscendC::MicroAPI::DataCopy(tempReg2, means2dYPtr + repeatIdx * ALIGN_VALUE); // meansy

                AscendC::MicroAPI::Sub(rectMinwReg, tempReg1, widthReg, maskReg);
                AscendC::MicroAPI::Sub(rectMinhReg, tempReg2, heightReg, maskReg);
                AscendC::MicroAPI::Muls(tempReg3, rectMinwReg, (ONE_FLOAT_VALUE / tileSize), maskReg);
                AscendC::MicroAPI::Muls(tempReg4, rectMinhReg, (ONE_FLOAT_VALUE / tileSize), maskReg);

                AscendC::MicroAPI::Maxs(rectMaxwReg, tempReg3, ZERO_FLOAT_VALUE, maskReg);
                AscendC::MicroAPI::Maxs(rectMaxhReg, tempReg4, ZERO_FLOAT_VALUE, maskReg);
                AscendC::MicroAPI::Truncate<float, AscendC::RoundMode::CAST_FLOOR, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tempReg3, rectMaxwReg, maskReg);
                AscendC::MicroAPI::Truncate<float, AscendC::RoundMode::CAST_FLOOR, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tempReg4, rectMaxhReg, maskReg);
                AscendC::MicroAPI::Mins(rectMinwReg, tempReg3, gridX, maskReg);
                AscendC::MicroAPI::Mins(rectMinhReg, tempReg4, gridY, maskReg);

                AscendC::MicroAPI::Add(rectMaxwReg, tempReg1, widthReg, maskReg);
                AscendC::MicroAPI::Add(rectMaxhReg, tempReg2, heightReg, maskReg);
                AscendC::MicroAPI::Muls(tempReg3, rectMaxwReg, (ONE_FLOAT_VALUE / tileSize), maskReg);
                AscendC::MicroAPI::Muls(tempReg4, rectMaxhReg, (ONE_FLOAT_VALUE / tileSize), maskReg);
                AscendC::MicroAPI::Adds(tempReg1, tempReg3, ONE_FLOAT_VALUE, maskReg);
                AscendC::MicroAPI::Adds(tempReg2, tempReg4, ONE_FLOAT_VALUE, maskReg);

                AscendC::MicroAPI::Maxs(rectMaxwReg, tempReg1, ZERO_FLOAT_VALUE, maskReg);
                AscendC::MicroAPI::Maxs(rectMaxhReg, tempReg2, ZERO_FLOAT_VALUE, maskReg);
                AscendC::MicroAPI::Truncate<float, AscendC::RoundMode::CAST_FLOOR, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tempReg3, rectMaxwReg, maskReg);
                AscendC::MicroAPI::Truncate<float, AscendC::RoundMode::CAST_FLOOR, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tempReg4, rectMaxhReg, maskReg);
                AscendC::MicroAPI::Mins(rectMaxwReg, tempReg3, gridX, maskReg);
                AscendC::MicroAPI::Mins(rectMaxhReg, tempReg4, gridY, maskReg);

                // 3. compute valid points and gathermask
                AscendC::MicroAPI::Sub(tempReg1, rectMaxwReg, rectMinwReg, maskReg);
                AscendC::MicroAPI::Sub(tempReg2, rectMaxhReg, rectMinhReg, maskReg);
                AscendC::MicroAPI::Mul(tempReg3, tempReg1, tempReg2, maskReg);

                // 4. regTensor copyout
                AscendC::MicroAPI::StoreAlign(rectMinwPtr + repeatIdx * ALIGN_VALUE, rectMinwReg, maskReg);
                AscendC::MicroAPI::StoreAlign(rectMinhPtr + repeatIdx * ALIGN_VALUE, rectMinhReg, maskReg);
                AscendC::MicroAPI::StoreAlign(rectMaxwPtr + repeatIdx * ALIGN_VALUE, rectMaxwReg, maskReg);
                AscendC::MicroAPI::StoreAlign(rectMaxhPtr + repeatIdx * ALIGN_VALUE, rectMaxhReg, maskReg);
                AscendC::MicroAPI::StoreAlign(powerPtr + repeatIdx * ALIGN_VALUE, powerReg, maskReg);
                AscendC::MicroAPI::StoreAlign(tileNumPerGaussPtr + repeatIdx * ALIGN_VALUE, tempReg3, maskReg);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
            }
        }
    }

    __aicore__ inline uint64_t GatherValidPoint(uint32_t taskLoopIndex)
    {
        uint64_t rsvdGSCnt;
        uint32_t gatherMaskLen = (taskLoopIndex == taskLoop - 1) ? (taskNumPerCore - taskLoopIndex * taskNumPerLoop) : taskNumPerLoop;
        GatherMaskParams gatherMaskParams = {1, 1, 32, 1};

        CreateVecIndex(MaskTensor, static_cast<float>(gatherBlockStartAddr + taskLoopIndex * taskNumPerLoop), gatherMaskLen);
        CompareScalar(CompareTensor, ComputingTensor, ZERO_FLOAT_VALUE, CMPMODE::GT, taskNumPerLoop);
        IsNan(ComputingTensor[taskNumPerLoop], ComputingTensor, taskNumPerLoop);
        CompareScalar(CompareTensor[taskNumPerLoop], ComputingTensor[taskNumPerLoop], ZERO_FLOAT_VALUE, CMPMODE::EQ, taskNumPerLoop);
        And(CompareTensor, CompareTensor, CompareTensor[taskNumPerLoop], taskNumPerLoop);

        GatherMask(GatherIndexTensor, MaskTensor, CompareTensor.ReinterpretCast<uint32_t>(), true, gatherMaskLen, gatherMaskParams, rsvdGSCnt);
        GatherMask(ComputingTensor[taskNumPerLoop], ComputingTensor, CompareTensor.ReinterpretCast<uint32_t>(), true, gatherMaskLen, gatherMaskParams, rsvdGSCnt);
        GatherMask(ComputingTensor[taskNumPerLoop * 2], InputTensor[taskNumPerLoop * 6], CompareTensor.ReinterpretCast<uint32_t>(), true, gatherMaskLen, gatherMaskParams, rsvdGSCnt);
        GatherMask(ComputingTensor[taskNumPerLoop * 3], InputTensor[taskNumPerLoop * 7], CompareTensor.ReinterpretCast<uint32_t>(), true, gatherMaskLen, gatherMaskParams, rsvdGSCnt);
        GatherMask(ComputingTensor[taskNumPerLoop * 4], InputTensor[taskNumPerLoop * 8], CompareTensor.ReinterpretCast<uint32_t>(), true, gatherMaskLen, gatherMaskParams, rsvdGSCnt);
        GatherMask(ComputingTensor[taskNumPerLoop * 5], InputTensor[taskNumPerLoop * 9], CompareTensor.ReinterpretCast<uint32_t>(), true, gatherMaskLen, gatherMaskParams, rsvdGSCnt);
        GatherMask(ComputingTensor[taskNumPerLoop * 6], InputTensor[taskNumPerLoop * 10], CompareTensor.ReinterpretCast<uint32_t>(), true, gatherMaskLen, gatherMaskParams, rsvdGSCnt);
        return rsvdGSCnt;
    }

    __aicore__ inline void CopyOutRect(uint32_t batchIdx, uint32_t cameraIdx, uint64_t rsvdGSCnt)
    {
        // gather_result GM: 0 - gather_index, 1 - (max_x - min_x) * (max_y -min_y), 2 - minx, 3 - miny, 4 - maxx, 5 - maxy, 6 - power.
        // gather_result GM shape: [gaussNum * gatherNum], 每个core根据taskStartIndex确定写入位置.
        uint16_t copyoutPadLength = rsvdGSCnt * FLOAT_SIZE;
        uint32_t bcOffset = batchIdx * cameraNum * gaussNum + cameraIdx * gaussNum;
        DataCopyParams dataCopyParams{1, copyoutPadLength, 0, 0};
        DataCopyPad(gatherresultGM[gatherBlockStartAddr + gatherStartIndex + bcOffset * GATHER_NUM], GatherIndexTensor, dataCopyParams);
        DataCopyPad(gatherresultGM[gatherBlockStartAddr + gatherStartIndex + gaussNum + bcOffset * GATHER_NUM], ComputingTensor[taskNumPerLoop * 2], dataCopyParams);
        DataCopyPad(gatherresultGM[gatherBlockStartAddr + gatherStartIndex + gaussNum * 2 + bcOffset * GATHER_NUM], ComputingTensor[taskNumPerLoop * 3], dataCopyParams);
        DataCopyPad(gatherresultGM[gatherBlockStartAddr + gatherStartIndex + gaussNum * 3 + bcOffset * GATHER_NUM], ComputingTensor[taskNumPerLoop * 4], dataCopyParams);
        DataCopyPad(gatherresultGM[gatherBlockStartAddr + gatherStartIndex + gaussNum * 4 + bcOffset * GATHER_NUM], ComputingTensor[taskNumPerLoop * 5], dataCopyParams);
        DataCopyPad(gatherresultGM[gatherBlockStartAddr + gatherStartIndex + gaussNum * 5 + bcOffset * GATHER_NUM], ComputingTensor[taskNumPerLoop * 6], dataCopyParams);
        DataCopyPad(tilesPerGaussGM[gatherBlockStartAddr + gatherStartIndex + bcOffset], ComputingTensor[taskNumPerLoop], dataCopyParams);
        gatherStartIndex += rsvdGSCnt;
    }
private:
    TPipe *_pipe;
    TBuf <TPosition::VECCALC> InputTensorBuffer, MaskTensorBuffer;
    TBuf <TPosition::VECCALC> ComputingTensorBuffer, CompareTensorBuffer, GatherIndexTensorBuffer;

    LocalTensor<float> InputTensor, MaskTensor, ComputingTensor, GatherIndexTensor;
    LocalTensor<uint8_t> CompareTensor;

    GlobalTensor<DTYPE_MEANS2D> means2dGM;
    GlobalTensor<DTYPE_CNT> cntGM;
    GlobalTensor<DTYPE_OPACITY> opacityGM;
    GlobalTensor<DTYPE_COVARS2D> covars2dGM;
    GlobalTensor<float> gatherresultGM;
    GlobalTensor<float> tilesPerGaussGM;
    GlobalTensor<int32_t> gatherValidGaussGM;

    float imageWidth, imageHeight, tileSize;
    uint32_t batchSize, cameraNum, gaussNum, tailNum;
    uint32_t taskNumPerCore, taskNumPerScore, taskNumPerLcore, numScore, numLcore, blockDim;
    uint32_t taskNumPerLoop, taskStartIndex, taskLoop, numTile;
    uint64_t blockIndex, ubTotalSize, gatherStartIndex, gatherBlockStartAddr;
    bool continueFlag;
    bool usePolynomial;
    bool useTighterCulling;
    bool useTightestCulling;
};

extern "C" __global__ __aicore__ void gather_gauss_attrs_for_cbs(GM_ADDR means2d, GM_ADDR opacity, \
                                                                 GM_ADDR covars2d, GM_ADDR cnt, \
                                                                 GM_ADDR gather_result, GM_ADDR tiles_per_gauss, GM_ADDR gather_valid_gauss, \
                                                                 GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA(tiling_data, tiling);

    if (TILING_KEY_IS(1)) {
        GatherGaussAttrsForCbs op;
        op.Init(means2d, opacity, covars2d, cnt, gather_result, tiles_per_gauss, gather_valid_gauss, &tiling_data, &pipe);
        op.Process();
    }
}