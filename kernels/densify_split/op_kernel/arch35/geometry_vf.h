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

struct DensifyGeometryRegs {
    MicroAPI::MaskReg mask;
    MicroAPI::MaskReg m0;
    MicroAPI::MaskReg m1;
    MicroAPI::MaskReg m2;
    MicroAPI::MaskReg cmp0;
    MicroAPI::MaskReg cmp1;
    MicroAPI::MaskReg claimed;
    MicroAPI::RegTensor<float> w;
    MicroAPI::RegTensor<float> x;
    MicroAPI::RegTensor<float> y;
    MicroAPI::RegTensor<float> z;
    MicroAPI::RegTensor<float> norm;
    MicroAPI::RegTensor<float> s0;
    MicroAPI::RegTensor<float> s1;
    MicroAPI::RegTensor<float> s2;
    MicroAPI::RegTensor<float> sx;
    MicroAPI::RegTensor<float> sy;
    MicroAPI::RegTensor<float> sz;
    MicroAPI::RegTensor<float> zero;
    MicroAPI::RegTensor<float> one;
    MicroAPI::RegTensor<float> rot_a;
    MicroAPI::RegTensor<float> rot_b;
    MicroAPI::RegTensor<float> rot_c;
    MicroAPI::RegTensor<float> delta;
    MicroAPI::RegTensor<float> center;
    MicroAPI::RegTensor<float> result;
    MicroAPI::RegTensor<float> opacity;
    MicroAPI::RegTensor<float> tmp0;
    MicroAPI::RegTensor<float> tmp1;
    MicroAPI::RegTensor<float> denom;
};

__aicore__ inline void geometry_init(DensifyGeometryRegs &r)
{
    r.mask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    r.m0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    r.m1 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    r.m2 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    r.cmp0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    r.cmp1 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    r.claimed = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(r.zero, 0.0f, r.mask);
    MicroAPI::Duplicate(r.one, 1.0f, r.mask);
    MicroAPI::Duplicate(r.denom, 1.7f, r.mask);
}

__aicore__ inline void geometry_load_quat(DensifyGeometryRegs &r, __ubuf__ float *tile, uint16_t chunk)
{
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.w, tile + 3 * 896 + 64 * chunk);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.x, tile + 4 * 896 + 64 * chunk);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.y, tile + 5 * 896 + 64 * chunk);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.z, tile + 6 * 896 + 64 * chunk);
}

__aicore__ inline void geometry_normalize_quat(DensifyGeometryRegs &r)
{
    MicroAPI::Mul(r.tmp0, r.w, r.w, r.mask);
    MicroAPI::Mul(r.tmp1, r.x, r.x, r.mask);
    MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
    MicroAPI::Mul(r.tmp1, r.y, r.y, r.mask);
    MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
    MicroAPI::Mul(r.tmp1, r.z, r.z, r.mask);
    MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
    MicroAPI::Sqrt(r.norm, r.tmp0, r.mask);
    MicroAPI::Maxs(r.norm, r.norm, 1e-12f, r.mask);
    MicroAPI::Div(r.w, r.w, r.norm, r.mask);
    MicroAPI::Div(r.x, r.x, r.norm, r.mask);
    MicroAPI::Div(r.y, r.y, r.norm, r.mask);
    MicroAPI::Div(r.z, r.z, r.norm, r.mask);
}

__aicore__ inline void geometry_load_scales(DensifyGeometryRegs &r, __ubuf__ float *tile, uint16_t chunk)
{
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.s0, tile + 7 * 896 + 64 * chunk);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.s1, tile + 8 * 896 + 64 * chunk);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.s2, tile + 9 * 896 + 64 * chunk);
}

__aicore__ inline void geometry_select_long_axis(DensifyGeometryRegs &r, int edc)
{
    MicroAPI::Compare<float, CMPMODE::GE>(r.cmp0, r.s0, r.s1, r.mask);
    MicroAPI::Compare<float, CMPMODE::GE>(r.cmp1, r.s0, r.s2, r.mask);
    MicroAPI::MaskAnd(r.m0, r.cmp0, r.cmp1, r.mask);
    MicroAPI::Compare<float, CMPMODE::GT>(r.cmp0, r.s1, r.s0, r.mask);
    MicroAPI::Compare<float, CMPMODE::GE>(r.cmp1, r.s1, r.s2, r.mask);
    MicroAPI::MaskAnd(r.m1, r.cmp0, r.cmp1, r.mask);
    MicroAPI::MaskOr(r.claimed, r.m0, r.m1, r.mask);
    MicroAPI::MaskNot(r.m2, r.claimed, r.mask);
    MicroAPI::Select(r.sx, r.s0, r.zero, r.m0);
    MicroAPI::Select(r.sy, r.s1, r.zero, r.m1);
    MicroAPI::Select(r.sz, r.s2, r.zero, r.m2);
    if (edc == 1) {
        MicroAPI::Muls(r.sx, r.sx, 1.5f, r.mask);
        MicroAPI::Muls(r.sy, r.sy, 1.5f, r.mask);
        MicroAPI::Muls(r.sz, r.sz, 1.5f, r.mask);
    } else {
        MicroAPI::Muls(r.sx, r.sx, 0.5f, r.mask);
        MicroAPI::Muls(r.sy, r.sy, 0.5f, r.mask);
        MicroAPI::Muls(r.sz, r.sz, 0.5f, r.mask);
    }
}

template <int AXIS>
__aicore__ inline void geometry_rot_axis(DensifyGeometryRegs &r)
{
    if constexpr (AXIS == 0) {
        MicroAPI::Mul(r.tmp0, r.y, r.y, r.mask);
        MicroAPI::Mul(r.tmp1, r.z, r.z, r.mask);
        MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.tmp0, r.tmp0, 2.0f, r.mask);
        MicroAPI::Sub(r.rot_a, r.one, r.tmp0, r.mask);
        MicroAPI::Mul(r.tmp0, r.x, r.y, r.mask);
        MicroAPI::Mul(r.tmp1, r.w, r.z, r.mask);
        MicroAPI::Sub(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.rot_b, r.tmp0, 2.0f, r.mask);
        MicroAPI::Mul(r.tmp0, r.x, r.z, r.mask);
        MicroAPI::Mul(r.tmp1, r.w, r.y, r.mask);
        MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.rot_c, r.tmp0, 2.0f, r.mask);
    } else if constexpr (AXIS == 1) {
        MicroAPI::Mul(r.tmp0, r.x, r.y, r.mask);
        MicroAPI::Mul(r.tmp1, r.w, r.z, r.mask);
        MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.rot_a, r.tmp0, 2.0f, r.mask);
        MicroAPI::Mul(r.tmp0, r.x, r.x, r.mask);
        MicroAPI::Mul(r.tmp1, r.z, r.z, r.mask);
        MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.tmp0, r.tmp0, 2.0f, r.mask);
        MicroAPI::Sub(r.rot_b, r.one, r.tmp0, r.mask);
        MicroAPI::Mul(r.tmp0, r.y, r.z, r.mask);
        MicroAPI::Mul(r.tmp1, r.w, r.x, r.mask);
        MicroAPI::Sub(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.rot_c, r.tmp0, 2.0f, r.mask);
    } else {
        MicroAPI::Mul(r.tmp0, r.x, r.z, r.mask);
        MicroAPI::Mul(r.tmp1, r.w, r.y, r.mask);
        MicroAPI::Sub(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.rot_a, r.tmp0, 2.0f, r.mask);
        MicroAPI::Mul(r.tmp0, r.y, r.z, r.mask);
        MicroAPI::Mul(r.tmp1, r.w, r.x, r.mask);
        MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.rot_b, r.tmp0, 2.0f, r.mask);
        MicroAPI::Mul(r.tmp0, r.x, r.x, r.mask);
        MicroAPI::Mul(r.tmp1, r.y, r.y, r.mask);
        MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
        MicroAPI::Muls(r.tmp0, r.tmp0, 2.0f, r.mask);
        MicroAPI::Sub(r.rot_c, r.one, r.tmp0, r.mask);
    }
}

template <int AXIS>
__aicore__ inline void geometry_rot_delta(DensifyGeometryRegs &r)
{
    geometry_rot_axis<AXIS>(r);
    MicroAPI::Mul(r.tmp0, r.rot_a, r.sx, r.mask);
    MicroAPI::Mul(r.tmp1, r.rot_b, r.sy, r.mask);
    MicroAPI::Add(r.tmp0, r.tmp0, r.tmp1, r.mask);
    MicroAPI::Mul(r.tmp1, r.rot_c, r.sz, r.mask);
    MicroAPI::Add(r.delta, r.tmp0, r.tmp1, r.mask);
}

__aicore__ inline void geometry_store_pair(DensifyGeometryRegs &r, __ubuf__ float *tile, __ubuf__ float *out,
                                           uint16_t chunk, int axis)
{
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.center, tile + axis * 896 + 64 * chunk);
    MicroAPI::Add(r.result, r.center, r.delta, r.mask);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + axis * 896 + 64 * chunk, r.result,
                                                                    r.mask);
    MicroAPI::Sub(r.result, r.center, r.delta, r.mask);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + (3 + axis) * 896 + 64 * chunk, r.result,
                                                                    r.mask);
}

__aicore__ inline void geometry_store_plus(DensifyGeometryRegs &r, __ubuf__ float *tile, __ubuf__ float *out,
                                           uint16_t chunk, int axis, int base)
{
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.center, tile + axis * 896 + 64 * chunk);
    MicroAPI::Add(r.result, r.center, r.delta, r.mask);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + (base + axis) * 896 + 64 * chunk, r.result,
                                                                    r.mask);
}

__aicore__ inline void geometry_load_noise_scale(DensifyGeometryRegs &r, __ubuf__ float *tile, uint16_t chunk,
                                                 int row)
{
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.sx, tile + row * 896 + 64 * chunk);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.sy, tile + (row + 1) * 896 + 64 * chunk);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.sz, tile + (row + 2) * 896 + 64 * chunk);
    MicroAPI::Mul(r.sx, r.sx, r.s0, r.mask);
    MicroAPI::Mul(r.sy, r.sy, r.s1, r.mask);
    MicroAPI::Mul(r.sz, r.sz, r.s2, r.mask);
}

__aicore__ inline void geometry_scale_s(DensifyGeometryRegs &r, float factor)
{
    MicroAPI::Muls(r.s0, r.s0, factor, r.mask);
    MicroAPI::Muls(r.s1, r.s1, factor, r.mask);
    MicroAPI::Muls(r.s2, r.s2, factor, r.mask);
}

__aicore__ inline void geometry_standard_split(DensifyGeometryRegs &r, __ubuf__ float *tile, __ubuf__ float *out,
                                               uint16_t chunk)
{
    geometry_load_noise_scale(r, tile, chunk, 11);
    geometry_rot_delta<0>(r);
    geometry_store_plus(r, tile, out, chunk, 0, 0);
    geometry_rot_delta<1>(r);
    geometry_store_plus(r, tile, out, chunk, 1, 0);
    geometry_rot_delta<2>(r);
    geometry_store_plus(r, tile, out, chunk, 2, 0);
    geometry_load_noise_scale(r, tile, chunk, 14);
    geometry_rot_delta<0>(r);
    geometry_store_plus(r, tile, out, chunk, 0, 3);
    geometry_rot_delta<1>(r);
    geometry_store_plus(r, tile, out, chunk, 1, 3);
    geometry_rot_delta<2>(r);
    geometry_store_plus(r, tile, out, chunk, 2, 3);
    geometry_scale_s(r, 0.625f);
}

__aicore__ inline void geometry_finish_long_axis(DensifyGeometryRegs &r, int edc)
{
    if (edc == 1) {
        MicroAPI::Div(r.tmp0, r.s0, r.denom, r.mask);
        MicroAPI::Select(r.s0, r.tmp0, r.s0, r.m0);
        MicroAPI::Div(r.tmp0, r.s1, r.denom, r.mask);
        MicroAPI::Select(r.s1, r.tmp0, r.s1, r.m1);
        MicroAPI::Div(r.tmp0, r.s2, r.denom, r.mask);
        MicroAPI::Select(r.s2, r.tmp0, r.s2, r.m2);
        MicroAPI::Muls(r.s0, r.s0, 0.85f, r.mask);
        MicroAPI::Muls(r.s1, r.s1, 0.85f, r.mask);
        MicroAPI::Muls(r.s2, r.s2, 0.85f, r.mask);
    } else {
        MicroAPI::Muls(r.s0, r.s0, 0.75f, r.mask);
        MicroAPI::Muls(r.s1, r.s1, 0.75f, r.mask);
        MicroAPI::Muls(r.s2, r.s2, 0.75f, r.mask);
    }
}

__aicore__ inline void geometry_store_scales_opacity(DensifyGeometryRegs &r, __ubuf__ float *tile,
                                                     __ubuf__ float *out, uint16_t chunk, int long_axis)
{
    MicroAPI::Ln(r.s0, r.s0, r.mask);
    MicroAPI::Ln(r.s1, r.s1, r.mask);
    MicroAPI::Ln(r.s2, r.s2, r.mask);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + 6 * 896 + 64 * chunk, r.s0, r.mask);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + 7 * 896 + 64 * chunk, r.s1, r.mask);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + 8 * 896 + 64 * chunk, r.s2, r.mask);
    MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_NORM>(r.opacity, tile + 10 * 896 + 64 * chunk);
    if (long_axis == 1) {
        MicroAPI::Muls(r.opacity, r.opacity, 0.6f, r.mask);
    }
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + 9 * 896 + 64 * chunk, r.opacity, r.mask);
}

__aicore__ inline void geometry_chunk(DensifyGeometryRegs &r, __ubuf__ float *tile, __ubuf__ float *out,
                                      uint16_t chunk, int long_axis, int edc)
{
    geometry_load_quat(r, tile, chunk);
    geometry_normalize_quat(r);
    geometry_load_scales(r, tile, chunk);
    if (long_axis == 1) {
        geometry_select_long_axis(r, edc);
        geometry_rot_delta<0>(r);
        geometry_store_pair(r, tile, out, chunk, 0);
        geometry_rot_delta<1>(r);
        geometry_store_pair(r, tile, out, chunk, 1);
        geometry_rot_delta<2>(r);
        geometry_store_pair(r, tile, out, chunk, 2);
        geometry_finish_long_axis(r, edc);
    } else {
        geometry_standard_split(r, tile, out, chunk);
    }
    geometry_store_scales_opacity(r, tile, out, chunk, long_axis);
}

__aicore__ inline void geometry_impl(__ubuf__ float *tile, __ubuf__ float *out, const int &groups,
                                     const int &long_axis, const int &edc)
{
    DensifyGeometryRegs r;
    geometry_init(r);
    for (uint16_t chunk = (uint16_t)0; chunk < (uint16_t)groups; ++chunk) {
        geometry_chunk(r, tile, out, chunk, long_axis, edc);
    }
}

__aicore__ inline void geometry_vf(__ubuf__ float *tile, __ubuf__ float *out, const int &groups, const int &long_axis,
                                   const int &edc)
{
    __VEC_SCOPE__
    {
        geometry_impl(tile, out, groups, long_axis, edc);
    }
}
