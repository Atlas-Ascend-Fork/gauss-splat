#pragma once
#include "tensorutils.h"

__aicore__ inline void _zero_lane0_vf(__ubuf__ float* buf){
    __VEC_SCOPE__
    {
        MicroAPI::MaskReg _tmp_maskreg_0 = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::RegTensor<float> z;
        MicroAPI::Duplicate(z, 0.0f, _tmp_maskreg_0);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(buf, z, _tmp_maskreg_0);
    }
}

