// src/kernels/cpu/iq_planes_avx2_vnni.cpp - Q4X nibble-packed IQ2_XXS expert rows (iq_planes.hpp), AVX-VNNI.
// Only called behind cpu_avxvnni_ok() when AVX-512 is absent.
#include "basalt/kernels/cpu/iq_planes.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>

#define BASALT_IQ_PLANES_VNNI 1
#define BASALT_IQ_PLANES_EXPORT(name) name##_avx2_vnni
#include "iq_planes_avx2_rows.inc"
