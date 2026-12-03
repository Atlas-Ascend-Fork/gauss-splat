# coding=utf-8
# FastGS variant package: parallel config / runner / strategy for FastGS.
# The upstream rasterization.config and gsplat ADCStrategy stay untouched;
# rasterization.runner only gains a config_extra passthrough on its render
# wrapper (default = full-image render); everything FastGS-specific lives here.
