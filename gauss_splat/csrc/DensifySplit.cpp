














#include "OpApiCommon.h"
#include "functions.h"
#include <string>
#include <cmath>
#include <torch/torch.h>
#include <ATen/ATen.h>
#include <limits>

using namespace NPU_NAME_SPACE;
using namespace std;

std::tuple<
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor>
densify_split(
    at::Tensor& means,
    at::Tensor& quats,
    at::Tensor& raw_scales,
    at::Tensor& raw_opacity,
    
    at::Tensor& scales,
    at::Tensor& opacity,

    at::Tensor& dc,
    at::Tensor& sh,
    at::Tensor& features_do,
    at::Tensor& ro,

    at::Tensor& clone_mask,
    at::Tensor& split_mask,
    at::Tensor& noise,

    int32_t clones,
    int32_t splits,
    int32_t long_axis,
    int32_t edc
) {
    // 
    constexpr int64_t DENSIFY_BLOCK = 896;

    //
    //
    //

    TORCH_CHECK(torch_npu::utils::is_npu(means),
                "means must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(quats),
                "quats must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(raw_scales),
                "raw_scales must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(raw_opacity),
                "raw_opacity must be NPU tensor");

    TORCH_CHECK(torch_npu::utils::is_npu(scales),
                "scales must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(opacity),
                "opacity must be NPU tensor");

    TORCH_CHECK(torch_npu::utils::is_npu(dc),
                "dc must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(sh),
                "sh must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(features_do),
                "features_do must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(ro),
                "ro must be NPU tensor");

    TORCH_CHECK(torch_npu::utils::is_npu(clone_mask),
                "clone_mask must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(split_mask),
                "split_mask must be NPU tensor");
    TORCH_CHECK(torch_npu::utils::is_npu(noise),
                "noise must be NPU tensor");

    //
    //
    //

    TORCH_CHECK(means.scalar_type() == at::kFloat,
                "means must be float32");
    TORCH_CHECK(quats.scalar_type() == at::kFloat,
                "quats must be float32");
    TORCH_CHECK(raw_scales.scalar_type() == at::kFloat,
                "raw_scales must be float32");
    TORCH_CHECK(raw_opacity.scalar_type() == at::kFloat,
                "raw_opacity must be float32");

    TORCH_CHECK(scales.scalar_type() == at::kFloat,
                "scales must be float32");
    TORCH_CHECK(opacity.scalar_type() == at::kFloat,
                "opacity must be float32");

    TORCH_CHECK(dc.scalar_type() == at::kFloat,
                "dc must be float32");
    TORCH_CHECK(sh.scalar_type() == at::kFloat,
                "sh must be float32");
    TORCH_CHECK(features_do.scalar_type() == at::kFloat,
                "features_do must be float32");
    TORCH_CHECK(ro.scalar_type() == at::kFloat,
                "ro must be float32");

    TORCH_CHECK(clone_mask.scalar_type() == at::kByte,
                "clone_mask must be uint8");
    TORCH_CHECK(split_mask.scalar_type() == at::kByte,
                "split_mask must be uint8");

    TORCH_CHECK(noise.scalar_type() == at::kFloat,
            "noise must be float32");

    //
    //
    //

    TORCH_CHECK(
        means.dim() == 2 && 
        means.size(0) == 3,
        "means must have shape [3, N]"
    );

    const int64_t n = means.size(1);

    TORCH_CHECK(
        quats.dim() == 2 && 
        quats.size(0) == 4 &&
        quats.size(1) == n,
        "quats must have shape [4, N]"
    );

    TORCH_CHECK(
        raw_scales.dim() == 2 && 
        raw_scales.size(0) == 3 &&
        raw_scales.size(1) == n,
        "raw_scales must have shape [3, N]"
    );    

    TORCH_CHECK(
        raw_opacity.dim() == 2 && 
        raw_opacity.size(0) == n &&
        raw_opacity.size(1) == 1,
        "raw_opacity must have shape [N, 1]"
    );    

    TORCH_CHECK(
        scales.dim() == 2 && 
        scales.size(0) == 3 &&
        scales.size(1) == n,
        "scales must have shape [3, N]"
    );    

    TORCH_CHECK(
        opacity.dim() == 2 && 
        opacity.size(0) == n &&
        opacity.size(1) == 1,
        "opacity must have shape [N, 1]"
    );    

    //
    //
    //

    TORCH_CHECK(
        dc.dim() == 3 && 
        dc.size(1) == 3 &&
        dc.size(2) == n,
        "dc must have shape [Kdc, 3, N]"
    );  

    TORCH_CHECK(
        sh.dim() == 3 && 
        sh.size(1) == 3 &&
        sh.size(2) == n,
        "sh must have shape [Ksh, 3, N]"
    );  

    TORCH_CHECK(
        features_do.dim() == 3 && 
        features_do.size(1) == 1 &&
        features_do.size(2) == n,
        "features_do must have shape [Kdo, 1, N]"
    );  

    TORCH_CHECK(
        ro.dim() == 3 && 
        ro.size(1) == 1 &&
        ro.size(2) == n,
        "ro must have shape [Kro, 1, N]"
    );  

    const int64_t kdc = dc.size(0);
    const int64_t ksh = sh.size(0);
    const int64_t kdo = features_do.size(0);
    const int64_t kro = ro.size(0);

    //
    const int64_t fdc = kdc * 3;
    const int64_t fsh = ksh * 3;
    const int64_t fdo = kdo;
    const int64_t fro = kro;

    //
    //
    //

    TORCH_CHECK(
        clone_mask.dim() == 1 && 
        clone_mask.size(0) == n,
        "clone_mask must have shape [N]"
    );

    TORCH_CHECK(
        clone_mask.dim() == 1 && 
        clone_mask.size(0) == n,
        "clone_mask must have shape [N]"
    );

    TORCH_CHECK(
        clone_mask.is_contiguous(),
        "clone_mask must be contiguous"
    );

    TORCH_CHECK(
        split_mask.is_contiguous(),
        "split_mask must be contiguous"
    );

    //
    //
    //
    //
    //
    //
    //
    //
    //
    //
    //
    //
    //

    TORCH_CHECK(
        clones >= 0,
        "clones must be >= 0"
    );

    TORCH_CHECK(
        splits >= 0,
        "splits must be >= 0"
    );

    const int64_t clones64 = 
        static_cast<int64_t>(clones);

    const int64_t splits64 = 
        static_cast<int64_t>(splits);

    const int64_t m = 
        clones64 + 2 * splits64;

    if (long_axis) {
        TORCH_CHECK(
            clones64 == 0,
            "long-axis split requires clones == 0"
        );
    }

    //
    //
    //

    const int64_t blocks = 
        (n + DENSIFY_BLOCK - 1) / DENSIFY_BLOCK;

        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //

        TORCH_CHECK(
            noise.dim() == 2 && 
            noise.size(0) == 3,
            "noise must have shape [3, sample_cols]"
        );

        const int64_t sample_cols = 
            noise.size(1);

        if (!long_axis && splits64 > 0) {
            TORCH_CHECK(
                sample_cols == 2 * splits64,
                "normal split noise must have shape [3, 2*S]"
            );
        } else {
            TORCH_CHECK(
                sample_cols == 0,
                "long-axis/no-split noise must have shape [3, 0]"
            );
        }

        //
        //
        //

        auto options = 
            means.options().dtype(at::kFloat);

        at::Tensor om = at::empty(
            {3, m},
            options
        );

        at::Tensor oq = at::empty(
            {4, m},
            options
        );

        at::Tensor os = at::empty(
            {3, m},
            options
        );

        at::Tensor oo = at::empty(
            {m, 1},
            options
        );

        at::Tensor odc = at::empty(
            {kdc, 3, m},
            options
        );

        at::Tensor osh = at::empty(
            {ksh, 3, m},
            options
        );

        at::Tensor odo = at::empty(
            {kdo, 1, m},
            options
        );

        at::Tensor oro = at::empty(
            {kro, 1, m},
            options
        );

        //
        //
        //

        if (m == 0) {
            return std::make_tuple(
                om,
                oq,
                os,
                oo,
                odc,
                osh,
                odo,
                oro
            );
        }

        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //
        //

        EXEC_NPU_CMD(
            aclnnDensifySplitKernel,

            //
            //
            //

            means,
            quats,
            raw_scales,
            raw_opacity,

            scales,
            opacity,

            dc,
            sh,
            features_do,
            ro,

            clone_mask,
            split_mask,
            noise,

            //
            //
            //

            n,
            m,
            clones64,
            splits64,

            kdc,
            ksh,
            kdo,
            kro,

            fdc,
            fsh,
            fdo,
            fro,

            blocks,
            long_axis,
            edc,
            sample_cols,

            //
            //
            //

            om,
            oq,
            os,
            oo,

            odc,
            osh,
            odo,
            oro
        );

        return std::make_tuple(
            om,
            oq,
            os,
            oo,
            odc,
            osh,
            odo,
            oro
        );
}