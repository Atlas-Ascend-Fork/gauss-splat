#include "functions.h"
#include "OpApiCommon.h"
#include <string>
#include <torch/torch.h>
#include <vector>
#include <algorithm>
#include <queue>

using namespace NPU_NAME_SPACE;
using namespace std;















at::Tensor get_row_render_schedule(const at::Tensor &nums_tensor, int num_cores, int tiles_per_row)
{
    auto device = nums_tensor.device();
    auto shape = nums_tensor.sizes();
    int64_t B = shape[0];
    int64_t C = shape[1];
    int64_t num_rows = shape[2];
    int64_t total_tile = num_rows * tiles_per_row;
    int64_t tile_basic_load = 1024 * tiles_per_row;
    // 转换到CPU处理
    at::Tensor cpu_nums = nums_tensor.to(torch::kCPU, torch::kLong);
    auto nums_ptr = cpu_nums.accessor<int64_t, 3>();

    // 输出缓冲区：每个核心分配 3 个值
    at::Tensor output_schedule = torch::zeros({B, C, num_cores * 3}, torch::kInt32);
    auto out_ptr = output_schedule.accessor<int64_t, 3>();

    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < C; ++c) {
            // 计算每行的累积和
            vector<int64_t> row_prefix_sum(num_rows, 0);
            for (int r = 0; r < num_rows; ++r) {
                if (r == 0) {
                    row_prefix_sum[r] = nums_ptr[b][c][r] + tile_basic_load;
                } else {
                    row_prefix_sum[r] = row_prefix_sum[r - 1] + nums_ptr[b][c][r] + tile_basic_load;
                }
            }

            // 计算总高斯数
            int64_t total_gaussians = row_prefix_sum.empty() ? 0 : row_prefix_sum.back();

            if (total_gaussians == 0) {
                // 如果没有高斯，所有核心空闲
                for (int core = 0; core < num_cores; ++core) {
                    out_ptr[b][c][core] = 0;
                    out_ptr[b][c][num_cores + core] = 0;
                    out_ptr[b][c][num_cores * 2 + core] = 0;
                }
                continue;
            }

            // 
            int64_t target_per_core = (total_gaussians + num_cores - 1) / num_cores;

            //

            int current_core = 0;
            int current_load = 0;
            int core_start_id = 0;
            int sta_offset = 0;
            int r = 0;
            int64_t row_count = nums_ptr[b][c][r] + tile_basic_load;
            int last_r = -1;
            while (r < num_rows) {
                //
                if (last_r != r) {
                    last_r = r;
                    row_count = nums_ptr[b][c][r] + tile_basic_load;
                }

                if (row_count + current_load > 1.1 * target_per_core) {
                    // 必须切分
                    int afford_num = target_per_core - current_load;
                    row_count -= afford_num;
                    int gs_num_per_tile = (nums_ptr[b][c][r] + tile_basic_load) / tiles_per_row;
                    int end_tile_id_in_row = afford_num / gs_num_per_tile;


                    out_ptr[b][c][current_core] = current_load + end_tile_id_in_row * gs_num_per_tile;



                    out_ptr[b][c][num_cores + current_core] = core_start_id;


                    int end_tile_id = r * tiles_per_row + end_tile_id_in_row + sta_offset;
                    out_ptr[b][c][num_cores * 2 + current_core] = end_tile_id;

                    if (current_core < num_cores - 1) {
                        current_core++;
                        current_load = 0;
                        core_start_id = end_tile_id;
                        sta_offset = end_tile_id_in_row;
                        //
                        continue;
                    }
                    else {
                        int end_tile_id = num_rows * tiles_per_row;
                        out_ptr[b][c][num_cores * 2 + current_core] = end_tile_id;
                        current_core++;
                        break;
                    }
                }

                current_load += row_count;

                //
                //
                int remaining_cores = num_cores - 1 - current_core;
                int remaining_rows = num_cores - 1 - r;

                bool should_switch = false;

                //
                if (current_load >= target_per_core && current_core < num_cores - 1) {
                    should_switch = true;
                }

                //
                if (remaining_cores > 0 && remaining_rows <= remaining_cores) {
                    should_switch = true;
                }

                //
                if (r == num_rows - 1) {
                    should_switch = true;
                }

                if (should_switch) {
                    out_ptr[b][c][current_core] = current_load;

                    //
                    out_ptr[b][c][num_cores + current_core] = core_start_id;

                    //
                    int end_tile_id = (r+1) * tiles_per_row;
                    out_ptr[b][c][num_cores * 2 + current_core] = end_tile_id;

                    current_core++;
                    current_load = 0;
                    sta_offset = 0;
                    core_start_id = end_tile_id;


                }
                r++;
                sta_offset = 0;
            }

            //
            for (int core = current_core; core < num_cores; ++core) {
                out_ptr[b][c][core] = 0;

                int end_tile_id = num_rows * tiles_per_row;
                out_ptr[b][c][num_cores + core] = end_tile_id;
                out_ptr[b][c][num_cores * 2 + core] = end_tile_id;
            }
        }
    }

    // 返回 NPU tensor
    return output_schedule.to(device);
}