#include "functions.h"
#include "OpApiCommon.h"
#include <string>
#include <torch/torch.h>

using namespace NPU_NAME_SPACE;
using namespace std;
static const int32_t BASE_WEIGHT = 512;

at::Tensor get_batch_render_schedule(const at::Tensor &nums_tensor, int num_bins)
    {
        auto device = nums_tensor.device();
        auto shape = nums_tensor.sizes();
        int64_t B = shape[0];
        int64_t C = shape[1];
        int64_t N = shape[2];
        // 转换为 std::vector<int>
        // at::Tensor cpu_tensor = nums_tensor.cpu();
        // std::vector<int> nums(cpu_tensor.data_ptr<long>(), cpu_tensor.data_ptr<long>() + cpu_tensor.numel());

        at::Tensor cpu_nums = nums_tensor.to(torch::kCPU, torch::kLong);
        auto nums_ptr = cpu_nums.accessor<int64_t, 3>();

        at::Tensor output_schedule = torch::zeros({B, C, num_bins * 2 + N}, torch::kInt32);
        auto out_ptr = output_schedule.accessor<int32_t, 3>();

        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < C; ++c) {
                // 1. 对 nums 进行排序，获取排序后的索引
                std::vector<int> tile_idxes(N);
                for (size_t i = 0; i < N; ++i)
                {
                    tile_idxes[i] = i;
                }
                std::sort(tile_idxes.begin(), tile_idxes.end(),
                        [&nums_ptr, b, c](int idx1, int idx2)
                        { return nums_ptr[b][c][idx1] < nums_ptr[b][c][idx2]; });

                // 2. 初始化 bins_new，存储每个 bin 的 tile 索引
                std::vector<std::vector<int>> bins_new(num_bins);

                // 3. 使用优先队列进行 bin 分配
                using Pair = std::pair<int, int>;
                std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pq;
                for (int i = 0; i < num_bins; ++i)
                {
                    pq.push({0, i});
                }

                // 从大到小分配 tile
                for (auto it = tile_idxes.rbegin(); it != tile_idxes.rend(); ++it)
                {
                    int tile_idx = *it;
                    auto [bin_num, idx] = pq.top();
                    pq.pop();
                    bins_new[idx].push_back(tile_idx);
                    pq.push({bin_num + nums_ptr[b][c][tile_idx] + BASE_WEIGHT, idx});
                }


                // // 4. 构建调度数组
                // std::vector<int> schedule(num_bins * 2 + N * 2, 0);

                // 填充 bin 大小和 tile 索引
                for (int i = 0; i < num_bins; ++ i) 
                {
                    if (i == 0)
                    {
                        out_ptr[b][c][i] = bins_new[i].size();
                        out_ptr[b][c][num_bins + i] = 0;
                        for (size_t j = 0; j < bins_new[i].size(); ++j)
                        {
                            out_ptr[b][c][num_bins * 2 + j] = bins_new[i][j];
                        }
                    }
                    else
                    {
                        out_ptr[b][c][i] = bins_new[i].size();
                        out_ptr[b][c][num_bins + i] = out_ptr[b][c][i + num_bins - 1] + bins_new[i-1].size();
                        for (size_t j = 0; j < bins_new[i].size(); ++j)
                        {
                            out_ptr[b][c][num_bins * 2 + out_ptr[b][c][num_bins + i] + j] = bins_new[i][j];
                        }
                    }
                }

                // // 填充累积和
                // int offset = num_bins * 2 + N;
                // for (size_t i = 0; i < N; ++i)
                // {
                //     if (i == 0)
                //     {
                //         out_ptr[b][c][offset + i] = nums_ptr[b][c][i];
                //     }
                //     else
                //     {
                //         out_ptr[b][c][offset + i] = nums_ptr[b][c][offset + i - 1] + nums_ptr[b][c][i];
                //     }
                // }
            }
        }


        // [0, num_bin-1] 每个bin包含的tile数量，[num_vec_core : num_vec_core * 2] 是每个bin 的tile数量的前缀和，
        // [num_bin, num_bin + nums] 处理的tile id
        // at::Tensor schedule_npu = at::tensor(schedule, at::dtype(torch::kInt64)).to(device);
        return output_schedule.to(device);
    }