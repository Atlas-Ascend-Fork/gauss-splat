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
#include "geometry_vf.h"
#include "prefix_vf.h"
#include "load_mask_geometry.h"
#include "prefix_block_counts.h"
#include "publish_counts.h"
#include "scatter_mask_attributes.h"
#include "stage_masks.h"
#include "cache_invalidate.h"

__aicore__ inline void densify_split_vec(GM_ADDR means_, GM_ADDR quats_, GM_ADDR raw_scales_, GM_ADDR raw_opacity_,
                                         GM_ADDR scales_, GM_ADDR opacity_, GM_ADDR dc_, GM_ADDR sh_,
                                         GM_ADDR features_do_, GM_ADDR ro_, GM_ADDR clone_mask_, GM_ADDR split_mask_,
                                         GM_ADDR noise_, GM_ADDR om_, GM_ADDR oq_, GM_ADDR os_, GM_ADDR oo_,
                                         GM_ADDR odc_, GM_ADDR osh_, GM_ADDR odo_, GM_ADDR oro_, GM_ADDR workspace,
                                         int n, int m, int clones, int splits, int kdc, int ksh, int kdo, int kro,
                                         int fdc, int fsh, int fdo, int fro, int blocks, int long_axis, int edc,
                                         int sample_cols)
{
    TPipe pipe;
    int _offset = 0;
    GlobalTensor<float> means;
    means.SetGlobalBuffer((__gm__ float *)means_);
    GlobalTensor<float> quats;
    quats.SetGlobalBuffer((__gm__ float *)quats_);
    GlobalTensor<float> raw_scales;
    raw_scales.SetGlobalBuffer((__gm__ float *)raw_scales_);
    GlobalTensor<float> raw_opacity;
    raw_opacity.SetGlobalBuffer((__gm__ float *)raw_opacity_);
    GlobalTensor<float> scales;
    scales.SetGlobalBuffer((__gm__ float *)scales_);
    GlobalTensor<float> opacity;
    opacity.SetGlobalBuffer((__gm__ float *)opacity_);
    GlobalTensor<float> dc;
    dc.SetGlobalBuffer((__gm__ float *)dc_);
    GlobalTensor<float> sh;
    sh.SetGlobalBuffer((__gm__ float *)sh_);
    GlobalTensor<float> features_do;
    features_do.SetGlobalBuffer((__gm__ float *)features_do_);
    GlobalTensor<float> ro;
    ro.SetGlobalBuffer((__gm__ float *)ro_);
    GlobalTensor<uint8_t> clone_mask;
    clone_mask.SetGlobalBuffer((__gm__ uint8_t *)clone_mask_);
    GlobalTensor<uint8_t> split_mask;
    split_mask.SetGlobalBuffer((__gm__ uint8_t *)split_mask_);
    GlobalTensor<float> noise;
    noise.SetGlobalBuffer((__gm__ float *)noise_);
    GlobalTensor<float> om;
    om.SetGlobalBuffer((__gm__ float *)om_);
    GlobalTensor<float> oq;
    oq.SetGlobalBuffer((__gm__ float *)oq_);
    GlobalTensor<float> os;
    os.SetGlobalBuffer((__gm__ float *)os_);
    GlobalTensor<float> oo;
    oo.SetGlobalBuffer((__gm__ float *)oo_);
    GlobalTensor<float> odc;
    odc.SetGlobalBuffer((__gm__ float *)odc_);
    GlobalTensor<float> osh;
    osh.SetGlobalBuffer((__gm__ float *)osh_);
    GlobalTensor<float> odo;
    odo.SetGlobalBuffer((__gm__ float *)odo_);
    GlobalTensor<float> oro;
    oro.SetGlobalBuffer((__gm__ float *)oro_);
    // counts and bases are separate GM buffers, with bases aligned to a 128B
    // cache line. In-place reuse (or sharing the boundary line) lets an AIV read
    // a stale D-cache line for the split base of its first block.
    int counts_len = 2 * blocks;
    int bases_offset = ((counts_len + CACHE_LINE_INTS - 1) / CACHE_LINE_INTS) * CACHE_LINE_INTS;
    auto tmp_counts_ptr = shiftAddr<int>(GetUserWorkspace(workspace), bases_offset, _offset);
    GlobalTensor<int> counts;
    counts.SetGlobalBuffer((__gm__ int *)tmp_counts_ptr);
    auto tmp_bases_ptr = shiftAddr<int>(GetUserWorkspace(workspace), counts_len, _offset);
    GlobalTensor<int> bases;
    bases.SetGlobalBuffer((__gm__ int *)tmp_bases_ptr);
    DBuff<float, TPosition::VECCALC> tile;
    tile.Init(17 * 896);
    DBuff<float, TPosition::VECCALC> result;
    result.Init(10 * 896);
    LocalTensor<int> flags = AllocateLocalTensor<TPosition::VECCALC, int>(2 * 896);
    LocalTensor<int> ranks = AllocateLocalTensor<TPosition::VECCALC, int>(2 * 896);
    int buf_cnt = 0;
    int num_cores = GetBlockNum();
    int core_idx = GetBlockIdx();
    int base_blocks = blocks / num_cores;
    int rem_blocks = blocks % num_cores;
    int begin = core_idx * base_blocks + Min(core_idx, rem_blocks);
    int end = begin + base_blocks + (core_idx < rem_blocks ? 1 : 0);
    for (int block = begin; block < end; block += 1) {
        int start = 896 * block;
        int count = Min(896, n - start);
        int groups = CeilDiv(count, 64);
        Simt::VF_CALL<stage_masks>(Simt::Dim3{512, 1, 1}, (__gm__ uint8_t *)(clone_mask).GetPhyAddr(),
                                   (__gm__ uint8_t *)(split_mask).GetPhyAddr(), (__ubuf__ int *)(flags).GetPhyAddr(),
                                   start, count, 64 * groups);
        prefix_vf((__ubuf__ int *)(flags).GetPhyAddr(), (__ubuf__ int *)(ranks).GetPhyAddr(), groups);
        Simt::VF_CALL<publish_counts>(Simt::Dim3{128, 1, 1}, (__ubuf__ int *)(ranks).GetPhyAddr(),
                                      (__gm__ int *)(counts).GetPhyAddr(), block, blocks, count);
    }
    SyncAIVAll();
    if (GetBlockIdx() == 0) {
        Simt::VF_CALL<invalidate_counts_lines>(Simt::Dim3{1, 1, 1}, (__gm__ int *)(counts).GetPhyAddr(), 2 * blocks);
        Simt::VF_CALL<prefix_block_counts>(Simt::Dim3{128, 1, 1}, (__gm__ int *)(counts).GetPhyAddr(),
                                           (__gm__ int *)(bases).GetPhyAddr(), blocks);
    }
    SyncAIVAll();
    Simt::VF_CALL<invalidate_bases_lines>(Simt::Dim3{1, 1, 1}, (__gm__ int *)(bases).GetPhyAddr(), begin, end, blocks);
    for (int block_1 = begin; block_1 < end; block_1 += 1) {
        int start_1 = 896 * block_1;
        int count_1 = Min(896, n - start_1);
        int groups_1 = CeilDiv(count_1, 64);
        Simt::VF_CALL<stage_masks>(Simt::Dim3{512, 1, 1}, (__gm__ uint8_t *)(clone_mask).GetPhyAddr(),
                                   (__gm__ uint8_t *)(split_mask).GetPhyAddr(), (__ubuf__ int *)(flags).GetPhyAddr(),
                                   start_1, count_1, 64 * groups_1);
        prefix_vf((__ubuf__ int *)(flags).GetPhyAddr(), (__ubuf__ int *)(ranks).GetPhyAddr(), groups_1);
        LocalTensor<float> result_buf = result.get(buf_cnt);
        if (splits > 0) {
            LocalTensor<float> tile_buf = tile.get(buf_cnt);
            Simt::VF_CALL<load_mask_geometry>(
                Simt::Dim3{512, 1, 1}, (__gm__ float *)(means).GetPhyAddr(), (__gm__ float *)(quats).GetPhyAddr(),
                (__gm__ float *)(scales).GetPhyAddr(), (__gm__ float *)(opacity).GetPhyAddr(),
                (__gm__ float *)(noise).GetPhyAddr(), (__ubuf__ int *)(flags).GetPhyAddr(),
                (__gm__ int *)(bases).GetPhyAddr(), (__ubuf__ int *)(ranks).GetPhyAddr(),
                (__ubuf__ float *)(tile_buf).GetPhyAddr(), start_1, count_1, n, splits, block_1, blocks, long_axis);
            geometry_vf((__ubuf__ float *)(tile_buf).GetPhyAddr(), (__ubuf__ float *)(result_buf).GetPhyAddr(),
                        groups_1, long_axis, edc);
        }
        Simt::VF_CALL<scatter_mask_attributes>(
            Simt::Dim3{1024, 1, 1}, (__gm__ float *)(means).GetPhyAddr(), (__gm__ float *)(quats).GetPhyAddr(),
            (__gm__ float *)(raw_scales).GetPhyAddr(), (__gm__ float *)(raw_opacity).GetPhyAddr(),
            (__gm__ float *)(dc).GetPhyAddr(), (__gm__ float *)(sh).GetPhyAddr(),
            (__gm__ float *)(features_do).GetPhyAddr(), (__gm__ float *)(ro).GetPhyAddr(),
            (__ubuf__ int *)(flags).GetPhyAddr(),
            (__gm__ int *)(bases).GetPhyAddr(), (__ubuf__ int *)(ranks).GetPhyAddr(),
            (__ubuf__ float *)(result_buf).GetPhyAddr(), (__gm__ float *)(om).GetPhyAddr(),
            (__gm__ float *)(oq).GetPhyAddr(), (__gm__ float *)(os).GetPhyAddr(), (__gm__ float *)(oo).GetPhyAddr(),
            (__gm__ float *)(odc).GetPhyAddr(), (__gm__ float *)(osh).GetPhyAddr(), (__gm__ float *)(odo).GetPhyAddr(),
            (__gm__ float *)(oro).GetPhyAddr(), start_1, count_1, n, m, clones, splits, block_1, blocks, fdc, fsh, fdo,
            fro);
        buf_cnt = buf_cnt + 1;
    }
}
