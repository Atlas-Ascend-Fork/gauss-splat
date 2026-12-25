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
#include "kernel_operator.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"

using namespace AscendC;

constexpr int CACHE_LINE_BYTES = 128;
constexpr int CACHE_LINE_INTS = CACHE_LINE_BYTES / sizeof(int);

__aicore__ inline void SyncAIVAll()
{
    PipeBarrier<PIPE_ALL>();
    SyncAll<true>();
}

__aicore__ inline int CeilDiv(int a, int b)
{
    return (b == 0) ? 0 : ((a + b - 1) / b);
}

template <typename T, typename T1, typename T2>
__aicore__ inline T1 shiftAddr(T1 base, uint64_t size, T2 &offset)
{
    auto res = base + offset;
    offset += size * sizeof(T);
    return res;
}

template <typename T1, typename T2>
__aicore__ inline T1 Min(T1 a, T2 b)
{
    return (a < b) ? a : b;
}

template <TPosition pos, typename T>
__aicore__ inline LocalTensor<T> AllocateLocalTensor(int len)
{
    TBuf<pos> tbuf;
    TPipe *ptr = GetTPipePtr();
    ptr->InitBuffer(tbuf, len * sizeof(T));
    return tbuf.template Get<T>();
}

template <typename T, TPosition pos>
class DBuff {
public:
    __aicore__ inline DBuff()
    {
    }
    __aicore__ inline void Init(int len)
    {
        TPipe *ptr = GetTPipePtr();
        ptr->InitBuffer(buf1, len * sizeof(T));
        ptr->InitBuffer(buf2, len * sizeof(T));
        tsr1 = buf1.template Get<T>();
        tsr2 = buf2.template Get<T>();
    }

    __aicore__ inline LocalTensor<T> get(int i)
    {
        if (i % 2 == 0) {
            return tsr1;
        } else {
            return tsr2;
        }
    }

private:
    TBuf<pos> buf1;
    TBuf<pos> buf2;
    LocalTensor<T> tsr1;
    LocalTensor<T> tsr2;
};
