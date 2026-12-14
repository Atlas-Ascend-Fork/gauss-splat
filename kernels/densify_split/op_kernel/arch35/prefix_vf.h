/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "densify_split_utils.h"

__aicore__ inline void prefix_vf(__ubuf__ int *src, __ubuf__ int *dst, const int &groups)
{
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_1 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<int, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<int> values;
        MicroAPI::RegTensor<int> shifted;
        MicroAPI::RegTensor<int> carry;
        MicroAPI::RegTensor<int> lane;
        MicroAPI::RegTensor<int> offset;
        MicroAPI::RegTensor<uint32_t> index;
        MicroAPI::RegTensor<uint32_t> last;
        MicroAPI::RegTensor<int> zero;
        MicroAPI::MaskReg active = MicroAPI::CreateMask<int, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Arange<int, MicroAPI::IndexOrder::INCREASE_ORDER>(lane, 0);
        MicroAPI::Duplicate(zero, 0, _tmp_maskreg_0);
        MicroAPI::Duplicate(last, 63, _tmp_maskreg_1);
        MicroAPI::Duplicate(carry, 0, _tmp_maskreg_0);
        for (uint16_t chunk = (uint16_t)0; chunk < (uint16_t)groups; ++chunk) {
            MicroAPI::LoadAlign<int, MicroAPI::LoadDist::DIST_NORM>(values, src + 64 * chunk);
            MicroAPI::Adds(offset, lane, -1, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_2 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_2, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(1), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -2, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_3 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_3, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(2), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -4, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_4 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_4, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(4), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -8, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_5 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_5, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(8), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -16, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_6 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_6, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(16), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -32, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_7 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_7, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(32), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Add(values, values, carry, _tmp_maskreg_0);
            MicroAPI::StoreAlign<int, MicroAPI::StoreDist::DIST_NORM_B32>(dst + 64 * chunk, values, _tmp_maskreg_0);
            MicroAPI::Gather(carry, values, last);
        }
        MicroAPI::Duplicate(carry, 0, _tmp_maskreg_0);
        for (uint16_t chunk_1 = (uint16_t)0; chunk_1 < (uint16_t)groups; ++chunk_1) {
            MicroAPI::LoadAlign<int, MicroAPI::LoadDist::DIST_NORM>(values, src + 1 * 896 + 64 * chunk_1);
            MicroAPI::Adds(offset, lane, -1, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_8 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_8, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(1), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -2, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_9 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_9, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(2), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -4, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_10 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_10, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(4), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -8, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_11 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_11, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(8), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -16, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_12 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_12, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(16), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Adds(offset, lane, -32, _tmp_maskreg_0);
            MicroAPI::Maxs(offset, offset, 0, _tmp_maskreg_0);
            MicroAPI::RegTensor<uint32_t> &_reg_13 = *(MicroAPI::RegTensor<uint32_t> *)&offset;
            MicroAPI::Copy(index, _reg_13, _tmp_maskreg_1);
            MicroAPI::Gather(shifted, values, index);
            MicroAPI::CompareScalar<int, CMPMODE::GE>(active, lane, (int)(32), _tmp_maskreg_0);
            MicroAPI::Select(shifted, shifted, zero, active);
            MicroAPI::Add(values, values, shifted, _tmp_maskreg_0);
            MicroAPI::Add(values, values, carry, _tmp_maskreg_0);
            MicroAPI::StoreAlign<int, MicroAPI::StoreDist::DIST_NORM_B32>(dst + 1 * 896 + 64 * chunk_1, values,
                                                                          _tmp_maskreg_0);
            MicroAPI::Gather(carry, values, last);
        }
    }
}
