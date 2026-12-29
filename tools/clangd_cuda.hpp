// Declare CUDA's keywords and built-ins so clangd can check .cu files. Only
// compile_commands.json includes this. NVRTC provides its own during the build.

#pragma once

#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))

// Clang's headers below declare newer intrinsics such as __shfl_sync by version.
#define CUDA_VERSION 10000

#define VECTOR_TYPES(name, type) \
    struct name##1 {             \
        type x;                  \
    };                           \
    struct name##2 {             \
        type x, y;               \
    };                           \
    struct name##3 {             \
        type x, y, z;            \
    };                           \
    struct name##4 {             \
        type x, y, z, w;         \
    }

VECTOR_TYPES(char, signed char);
VECTOR_TYPES(uchar, unsigned char);
VECTOR_TYPES(short, short);
VECTOR_TYPES(ushort, unsigned short);
VECTOR_TYPES(int, int);
VECTOR_TYPES(uint, unsigned int);
VECTOR_TYPES(long, long);
VECTOR_TYPES(ulong, unsigned long);
VECTOR_TYPES(longlong, long long);
VECTOR_TYPES(ulonglong, unsigned long long);
VECTOR_TYPES(float, float);
VECTOR_TYPES(double, double);

#undef VECTOR_TYPES

struct dim3 {
    unsigned int x, y, z;
};

// These come with clang and must stay in this order.
// clang-format off
#include <__clang_cuda_math_forward_declares.h>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <__clang_cuda_builtin_vars.h>
#include <__clang_cuda_libdevice_declares.h>
#include <__clang_cuda_device_functions.h>
#include <__clang_cuda_math.h>
#include <__clang_cuda_intrinsics.h>
// clang-format on
