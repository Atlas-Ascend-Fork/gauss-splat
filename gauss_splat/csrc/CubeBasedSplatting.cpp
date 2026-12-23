// Copyright (c) 2025 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "OpApiCommon.h"
#include "functions.h"
#include <string>
#include <cmath>
#include <torch/torch.h>
#include <ATen/ATen.h>
#include <limits>

using namespace NPU_NAME_SPACE;
using namespace std;

namespace {
constexpr uint32_t GATHER_MASK_LENGTH = 2048;
constexpr uint32_t GATHER_MASK_BWD_LENGTH = 1024;
constexpr uint32_t GATHER_NUM = 6;
constexpr uint32_t CACHELINE_SIZE_INT = 16;
constexpr uint32_t STAGE1 = 1;
constexpr uint32_t STAGE2 = 2;
}

// std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_stage1(at::Tensor& means2d, at::Tensor& opacity, at::Tensor& conics, 
std::tuple<at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_stage1(at::Tensor& means2d, at::Tensor& opacity, at::Tensor& conics,
                                             at::Tensor& covars2d, at::Tensor& cnt, at::Tensor& tile_grid, at::Tensor& colors, at::Tensor& depths, at::Tensor& gather_result, at::Tensor& tiles_per_gauss, at::Tensor& gather_valid_guass, at::Tensor& tiles_per_gauss_cumsum, int32_t image_width, int32_t image_height, int32_t tile_size, int32_t block_dim, bool use_polynomial, bool use_tighter_culling, bool use_tightest_culling) {
    TORCH_CHECK(torch_npu::utils::is_npu(means2d), "means2d must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(cnt), "cnt must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(opacity), "opacity must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(conics), "conics must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(covars2d), "covars2d must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tile_grid), "tile_grid must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(colors), "colors must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(depths), "depths must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(gather_result), "gather_result must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tiles_per_gauss), "tiles_per_gauss must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(gather_valid_guass), "gather_valid_guass must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tiles_per_gauss_cumsum), "tiles_per_gauss_cumsum must be NPU tensor");

    TORCH_CHECK(means2d.scalar_type() == at::kFloat,
        "means2d: float32 tensor expected but got a tensor with dtype: ", means2d.scalar_type());
    TORCH_CHECK(cnt.scalar_type() == at::kInt,
        "cnt: int32 tensor expected but got a tensor with dtype: ", cnt.scalar_type());
    TORCH_CHECK(opacity.scalar_type() == at::kFloat,
        "opacity: float32 tensor expected but got a tensor with dtype: ", opacity.scalar_type());
    TORCH_CHECK(conics.scalar_type() == at::kFloat,
        "conics: float32 tensor expected but got a tensor with dtype: ", conics.scalar_type());
    TORCH_CHECK(covars2d.scalar_type() == at::kFloat,
        "covars2d: float32 tensor expected but got a tensor with dtype: ", covars2d.scalar_type());
    TORCH_CHECK(tile_grid.scalar_type() == at::kFloat,
        "tile_grid: float32 tensor expected but got a tensor with dtype: ", tile_grid.scalar_type());
    TORCH_CHECK(colors.scalar_type() == at::kFloat,
        "colors: float32 tensor expected but got a tensor with dtype: ", colors.scalar_type());
    TORCH_CHECK(depths.scalar_type() == at::kFloat,
        "depths: float32 tensor expected but got a tensor with dtype: ", depths.scalar_type());
    TORCH_CHECK(gather_result.scalar_type() == at::kFloat,
        "gather_result: float32 tensor expected but got a tensor with dtype: ", gather_result.scalar_type());
    TORCH_CHECK(tiles_per_gauss.scalar_type() == at::kFloat,
        "tiles_per_gauss: float32 tensor expected but got a tensor with dtype: ", tiles_per_gauss.scalar_type());
    TORCH_CHECK(gather_valid_guass.scalar_type() == at::kInt,
        "gather_valid_guass: int32 tensor expected but got a tensor with dtype: ", gather_valid_guass.scalar_type());
    TORCH_CHECK(tiles_per_gauss_cumsum.scalar_type() == at::kInt,
        "tiles_per_gauss_cumsum: int32 tensor expected but got a tensor with dtype: ", tiles_per_gauss_cumsum.scalar_type());

    uint32_t batch_size = opacity.sizes()[0];
    uint32_t camera_num = opacity.sizes()[1];
    uint32_t gaussian_num = opacity.sizes()[3];
    uint32_t tile_num = tile_grid.sizes()[0];
    uint32_t pixel_num_per_tile = tile_size * tile_size;
    TORCH_CHECK(gather_result.dim() == 4 && gather_result.sizes()[0] == batch_size &&
        gather_result.sizes()[1] == camera_num && gather_result.sizes()[2] == GATHER_NUM &&
        gather_result.sizes()[3] == gaussian_num,
        "gather_result shape mismatch");
    TORCH_CHECK(tiles_per_gauss.dim() == 3 && tiles_per_gauss.size(0) == batch_size &&
        tiles_per_gauss.size(1) == camera_num && tiles_per_gauss.size(2) == gaussian_num,
        "tiles_per_gauss expected [", batch_size, ", ", camera_num, ", ", gaussian_num, "], got ", tiles_per_gauss.sizes());
    TORCH_CHECK(gather_valid_guass.dim() == 3 && gather_valid_guass.size(0) == batch_size &&
        gather_valid_guass.size(1) == camera_num && gather_valid_guass.size(2) == block_dim,
        "gather_valid_guass expected [", batch_size, ", ", camera_num, ", ", block_dim, "], got ", gather_valid_guass.sizes());
    TORCH_CHECK(tiles_per_gauss_cumsum.dim() == 3 && tiles_per_gauss_cumsum.size(0) == batch_size &&
        tiles_per_gauss_cumsum.size(1) == camera_num && tiles_per_gauss_cumsum.size(2) == gaussian_num,
        "tiles_per_gauss_cumsum expected [", batch_size, ", ", camera_num, ", ", gaussian_num, "], got ", tiles_per_gauss_cumsum.sizes());

    uint64_t tmp_offset = 0;
    uint64_t total_gauss_per_tiles = 0;

    EXEC_NPU_CMD(aclnnGatherGaussAttrsForCbs, means2d, opacity, covars2d, cnt, image_width,
                 image_height, tile_size, tile_num, use_polynomial, use_tighter_culling, use_tightest_culling, gather_result, tiles_per_gauss, gather_valid_guass);

    for (int bidx = 0; bidx < batch_size; bidx++) {
        for (int cidx = 0; cidx < camera_num; cidx++) {
            tiles_per_gauss_cumsum[bidx][cidx] = at::cumsum(tiles_per_gauss[bidx][cidx], 0, at::kInt);
            tmp_offset = static_cast<int>(tiles_per_gauss_cumsum[bidx][cidx][-1].item<int>());
            total_gauss_per_tiles = (tmp_offset >= total_gauss_per_tiles) ? tmp_offset : total_gauss_per_tiles;
        }
    }

    at::Tensor unsort_gather_tilekey_depth = at::empty({batch_size, camera_num, total_gauss_per_tiles}, opacity.options().dtype(at::kInt));
    at::Tensor unsort_gather_gauss_idx = at::empty({batch_size, camera_num, total_gauss_per_tiles}, opacity.options().dtype(at::kInt));
    unsort_gather_gauss_idx.fill_(-1);
    unsort_gather_tilekey_depth.fill_(-1);

    EXEC_NPU_CMD(aclnnCubeBasedSplattingVec, means2d, conics, depths, cnt, gather_result, tiles_per_gauss_cumsum, gather_valid_guass, image_width,
                 image_height, tile_size, tile_num, total_gauss_per_tiles, unsort_gather_tilekey_depth, 
                 unsort_gather_gauss_idx);

    auto [sort_gather_tilekey_depth, sort_indices] = unsort_gather_tilekey_depth.sort(2);
    sort_indices = sort_indices.to(at::kInt);


    // at::Tensor tile_gs_num = at::zeros({batch_size, camera_num, tile_num}, opacity.options().dtype(at::kInt));
    // at::Tensor tile_gs_start_pos = at::empty({batch_size, camera_num, tile_num}, opacity.options().dtype(at::kInt));
    // at::Tensor sort_tilekey = at::empty({batch_size, camera_num, total_gauss_per_tiles}, opacity.options().dtype(at::kInt));
    // at::Tensor sort_offset = at::empty({batch_size, camera_num}, opacity.options().dtype(at::kInt));

    // for (int bidx = 0; bidx < batch_size; bidx++) {
    //     for (int cidx = 0; cidx < camera_num; cidx++) {
    //         // sort_tilekey[bidx][cidx] = sort_gather_tilekey_depth[bidx][cidx].bitwise_right_shift(16).to(at::kInt);
    //         // auto [unique_vals, _, counts] = torch::unique_consecutive(sort_tilekey[bidx][cidx], false, true);
    //         auto [unique_vals, _, counts] = torch::unique_consecutive(sort_gather_tilekey_depth[bidx][cidx], false, true);
    //         sort_offset[bidx][cidx] = counts[0].item<int>();
    //         tile_gs_num[bidx][cidx].index_put_({unique_vals.slice(0, 1).to(at::kLong)}, counts.slice(0, 1).to(at::kInt));
    //         tile_gs_start_pos[bidx][cidx] = tile_gs_num[bidx][cidx].cumsum(0).to(at::kInt);
    //     }
    // }

    // return std::tie(unsort_gather_gauss_idx, sort_gather_tilekey_depth, sort_indices, tile_gs_num, tile_gs_start_pos, sort_offset);
    return std::tie(unsort_gather_gauss_idx, sort_gather_tilekey_depth, sort_indices);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_stage2(at::Tensor& means2d, at::Tensor& opacity, at::Tensor& vi, at::Tensor& conics, \
                                                               at::Tensor& colors, at::Tensor& depths, \
                                                               at::Tensor& sort_gather_tilekey_depth, \
                                                               at::Tensor& unsort_gather_gauss_idx, \
                                                               at::Tensor& sort_indices, \
                                                               at::Tensor& lb_sched, \
                                                               at::Tensor& tile_grid, \
                                                               at::Tensor& tile_gs_num, \
                                                               at::Tensor& tile_gs_start_pos, \
                                                               at::Tensor& bg_color, \
                                                               at::Tensor& weight_background, \
                                                               int32_t batch_size, int32_t camera_num, \
                                                               int32_t gauss_num, int32_t num_tile, \
                                                               int32_t tile_size, int32_t block_dim)
{
    TORCH_CHECK(torch_npu::utils::is_npu(sort_gather_tilekey_depth), "sort_gather_tilekey_depth must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(unsort_gather_gauss_idx), "unsort_gather_gauss_idx must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(sort_indices), "sort_indices must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(lb_sched), "lb_sched must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tile_grid), "tile_grid must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tile_gs_num), "tile_gs_num must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tile_gs_start_pos), "tile_gs_start_pos must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(bg_color), "bg_color must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(weight_background), "weight_background must be NPU tensor");
    TORCH_CHECK(sort_gather_tilekey_depth.scalar_type() == at::kInt,
        "sort_gather_tilekey_depth: int32 tensor expected but got a tensor with dtype: ", sort_gather_tilekey_depth.scalar_type());
    TORCH_CHECK(unsort_gather_gauss_idx.scalar_type() == at::kInt,
        "unsort_gather_gauss_idx: int32 tensor expected but got a tensor with dtype: ", unsort_gather_gauss_idx.scalar_type());
    TORCH_CHECK(sort_indices.scalar_type() == at::kInt,
        "sort_indices: int32 tensor expected but got a tensor with dtype: ", sort_indices.scalar_type());
    TORCH_CHECK(lb_sched.scalar_type() == at::kInt,
        "lb_sched: int32 tensor expected but got a tensor with dtype: ", lb_sched.scalar_type());
    TORCH_CHECK(tile_gs_num.scalar_type() == at::kInt,
        "tile_gs_num: int32 tensor expected but got a tensor with dtype: ", tile_gs_num.scalar_type());
    TORCH_CHECK(tile_gs_start_pos.scalar_type() == at::kInt,
        "tile_gs_start_pos: int32 tensor expected but got a tensor with dtype: ", tile_gs_start_pos.scalar_type());
    TORCH_CHECK(bg_color.scalar_type() == at::kFloat,
        "bg_color: kFloat tensor expected but got a tensor with dtype: ", bg_color.scalar_type());
    TORCH_CHECK(weight_background.scalar_type() == at::kFloat,
        "weight_background: kFloat tensor expected but got a tensor with dtype: ", weight_background.scalar_type());
    int pixel_num_per_tile = tile_size * tile_size;
    int color_dims = colors.sizes()[2];
    int opacity_dim = 1;
    int conics_dim = 3;
    int lb_sched_dim = block_dim*2 + num_tile;  // vector core * 2 + numtile in here!
    TORCH_CHECK(tile_gs_num.dim() == 3 && tile_gs_num.size(0) == batch_size &&
        tile_gs_num.size(1) == camera_num && tile_gs_num.size(2) == num_tile,
        "tile_gs_num expected [", batch_size, ", ", camera_num, ", ", num_tile, "], got ", tile_gs_num.sizes());
    TORCH_CHECK(tile_gs_start_pos.dim() == 3 && tile_gs_start_pos.size(0) == batch_size &&
        tile_gs_start_pos.size(1) == camera_num && tile_gs_start_pos.size(2) == num_tile,
        "tile_gs_start_pos expected [", batch_size, ", ", camera_num, ", ", num_tile, "], got ", tile_gs_start_pos.sizes());



    uint64_t total_gauss_per_tiles = sort_gather_tilekey_depth.sizes()[2];
    at::Tensor sort_gather_gauss_idx = at::empty({batch_size, camera_num, total_gauss_per_tiles}, sort_gather_tilekey_depth.options().dtype(at::kInt));
    at::Tensor gs_duplicated_features = at::empty({batch_size, camera_num, 6, total_gauss_per_tiles}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    at::Tensor gs_duplicated_rgbd = at::empty({batch_size, camera_num, 2 + color_dims, total_gauss_per_tiles}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    at::Tensor unnorm_render_result = at::empty({batch_size, camera_num, num_tile, 16, pixel_num_per_tile}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    at::Tensor render_result = at::empty({batch_size, camera_num, num_tile, 4, pixel_num_per_tile}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    at::Tensor render_weight = at::empty({batch_size, camera_num, num_tile, 1, pixel_num_per_tile}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    // alpha 一等输出：[B,C,T,1,P]，空 tile / 未写区域保持 0。
    at::Tensor render_alpha = at::zeros({batch_size, camera_num, num_tile, 1, pixel_num_per_tile}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    EXEC_NPU_CMD(aclnnCubeBasedSplattingCube, means2d, opacity, vi, conics, colors, depths, sort_gather_tilekey_depth, unsort_gather_gauss_idx, sort_indices, lb_sched, tile_grid, bg_color, weight_background, batch_size, camera_num, num_tile, gauss_num, tile_size, color_dims, total_gauss_per_tiles, opacity_dim, conics_dim, lb_sched_dim, block_dim, pixel_num_per_tile, sort_gather_gauss_idx, tile_gs_num, tile_gs_start_pos, unnorm_render_result, render_result, render_weight, render_alpha, gs_duplicated_features, gs_duplicated_rgbd);

    return std::tie(sort_gather_gauss_idx, tile_gs_num, tile_gs_start_pos, unnorm_render_result, render_result, render_weight, render_alpha, gs_duplicated_features, gs_duplicated_rgbd);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> cube_based_splatting_bwd(at::Tensor& d_color_norm, at::Tensor& render_color, 
                     at::Tensor& gs_duplicated_features, at::Tensor& gs_duplicated_rgbd, at::Tensor& tile_gs_num, at::Tensor& tile_gs_start_pos, at::Tensor& sort_gather_gauss_idx, at::Tensor& sort_gather_tilekey_depth,
                     at::Tensor& lb_sched, at::Tensor& v_weight, at::Tensor& bg_color, at::Tensor& weight_background, at::Tensor& opacity, at::Tensor& vi, const c10::optional<at::Tensor>& v_alpha, int32_t tile_size, int32_t render_channel_num, int32_t use_weight_loss, int32_t block_dim, int32_t gaussian_num, int32_t accuracy_backward,
                     at::Tensor& d_gs, at::Tensor& d_opacity, at::Tensor& d_vi, at::Tensor& alpha_max_out, at::Tensor& grad_abs_out) {
    TORCH_CHECK(torch_npu::utils::is_npu(d_color_norm), "d_color_norm must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(render_color), "render_color must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(gs_duplicated_features), "gs_duplicated_features must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(gs_duplicated_rgbd), "gs_duplicated_rgbd must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tile_gs_start_pos), "tile_gs_start_pos must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(sort_gather_gauss_idx), "sort_gather_gauss_idx must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(tile_gs_num), "tile_gs_num must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(lb_sched), "lb_sched must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(v_weight), "v_weight must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(d_gs), "d_gs must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(alpha_max_out), "alpha_max_out must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(opacity), "opacity must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(vi), "vi must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(d_opacity), "d_opacity must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(d_vi), "d_vi must be NPU tensor");

    TORCH_CHECK(d_color_norm.scalar_type() == at::kFloat,
        "d_color_norm: float32 tensor expected but got a tensor with dtype: ", d_color_norm.scalar_type());
    TORCH_CHECK(render_color.scalar_type() == at::kFloat,
        "render_color: float32 tensor expected but got a tensor with dtype: ", render_color.scalar_type());
    TORCH_CHECK(gs_duplicated_features.scalar_type() == at::kFloat,
        "gs_duplicated_features: kFloat tensor expected but got a tensor with dtype: ", gs_duplicated_features.scalar_type());
    TORCH_CHECK(gs_duplicated_rgbd.scalar_type() == at::kFloat,
        "gs_duplicated_rgbd: kFloat tensor expected but got a tensor with dtype: ", gs_duplicated_rgbd.scalar_type());
    TORCH_CHECK(tile_gs_start_pos.scalar_type() == at::kInt,
        "tile_gs_start_pos: int32 tensor expected but got a tensor with dtype: ", tile_gs_start_pos.scalar_type());
    TORCH_CHECK(sort_gather_gauss_idx.scalar_type() == at::kInt,
        "sort_gather_gauss_idx: kInt tensor expected but got a tensor with dtype: ", sort_gather_gauss_idx.scalar_type());
    TORCH_CHECK(tile_gs_num.scalar_type() == at::kInt,
        "tile_gs_num: kInt tensor expected but got a tensor with dtype: ", tile_gs_num.scalar_type());
    TORCH_CHECK(lb_sched.scalar_type() == at::kInt,
        "lb_sched: int32 tensor expected but got a tensor with dtype: ", lb_sched.scalar_type());
    TORCH_CHECK(v_weight.scalar_type() == at::kFloat,
        "v_weight: kFloat tensor expected but got a tensor with dtype: ", v_weight.scalar_type());
    TORCH_CHECK(d_gs.scalar_type() == at::kFloat,
        "d_gs: kFloat tensor expected but got a tensor with dtype: ", d_gs.scalar_type());
    TORCH_CHECK(alpha_max_out.scalar_type() == at::kFloat,
        "alpha_max_out: kFloat tensor expected but got a tensor with dtype: ", alpha_max_out.scalar_type());
    TORCH_CHECK(opacity.scalar_type() == at::kFloat,
        "opacity: kFloat tensor expected but got a tensor with dtype: ", opacity.scalar_type());
    TORCH_CHECK(vi.scalar_type() == at::kFloat,
        "vi: kFloat tensor expected but got a tensor with dtype: ", vi.scalar_type());
    TORCH_CHECK(d_opacity.scalar_type() == at::kFloat,
        "d_opacity: kFloat tensor expected but got a tensor with dtype: ", d_opacity.scalar_type());
    TORCH_CHECK(d_vi.scalar_type() == at::kFloat,
        "d_vi: kFloat tensor expected but got a tensor with dtype: ", d_vi.scalar_type());

    int batch_size = d_color_norm.sizes()[0];
    int camera_num = d_color_norm.sizes()[1];
    int pixel_num_per_tile = tile_size*tile_size;
    int total_gauss_all_tiles = sort_gather_tilekey_depth.sizes()[2];
    int num_tile = tile_gs_num.sizes()[2];
    int weight_dim = 1;
    int lb_sched_dim = block_dim + num_tile; // cube core * 2 + numtile in here!
    int render_channel_num_plus_one = render_channel_num + 1;

    // v_alpha（可选，索引 12）：dL/dalpha，元素数与 v_weight 一致（[B,C,T,1,P]）。
    // kernel 按稠密裸指针读取，因此必须 contiguous；缺失时走 use_alpha_grad=0 零开销路径。
    c10::optional<at::Tensor> v_alpha_contig;
    if (v_alpha.has_value() && v_alpha->defined()) {
        TORCH_CHECK(torch_npu::utils::is_npu(*v_alpha), "v_alpha must be NPU tensor");
        TORCH_CHECK(v_alpha->scalar_type() == at::kFloat,
            "v_alpha: kFloat tensor expected but got a tensor with dtype: ", v_alpha->scalar_type());
        TORCH_CHECK(v_alpha->numel() == v_weight.numel(),
            "v_alpha must have the same element count as v_weight (", v_weight.numel(),
            "), got ", v_alpha->numel());
        v_alpha_contig = v_alpha->contiguous();
    }

    // dL/d(weight_background)：由 kernel 归约产出（标量），供可学习背景权重使用。
    at::Tensor d_weight_background = at::zeros({1}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    // at::Tensor grad_abs_out = at::zeros({batch_size, camera_num, 2, gaussian_num}, sort_gather_tilekey_depth.options().dtype(at::kFloat));
    EXEC_NPU_CMD(aclnnCubeBasedSplattingBwd, d_color_norm, render_color, gs_duplicated_features, gs_duplicated_rgbd, 
            tile_gs_num, tile_gs_start_pos, sort_gather_gauss_idx, lb_sched, v_weight, bg_color, weight_background, opacity, vi, v_alpha_contig, batch_size, camera_num, num_tile, gaussian_num, total_gauss_all_tiles, tile_size, render_channel_num, use_weight_loss, weight_dim, lb_sched_dim, block_dim, pixel_num_per_tile, render_channel_num_plus_one, accuracy_backward, d_gs, d_opacity, d_vi, alpha_max_out, grad_abs_out, d_weight_background);
    return std::tie(d_gs, d_opacity, d_vi, d_weight_background);
}