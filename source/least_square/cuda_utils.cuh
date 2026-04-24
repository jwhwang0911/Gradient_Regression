#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <torch/extension.h>

#define OLS_EP 0.01f
#define MAX_DESIGN_DIM 12
#define IMAD(a, b, c) (__mul24((a), (b)) + (c))

__forceinline__ __host__ __device__ int iDivUp(int a, int b)
{
    return ((a % b) != 0) ? (a / b + 1) : (a / b);
}

__forceinline__ __host__ __device__ float4 operator+(float b, float4 a)
{
    return make_float4(a.x + b, a.y + b, a.z + b, a.w + b);
}

__forceinline__ __host__ __device__ float4 operator+(float4 a, float4 b)
{
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__forceinline__ __host__ __device__ void operator+=(float4 &a, float4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}

__forceinline__ __host__ __device__ float4 operator-(float4 a, float4 b)
{
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

__forceinline__ __host__ __device__ float4 operator-(float4 a, float b)
{
    return make_float4(a.x - b, a.y - b, a.z - b, a.w - b);
}

__forceinline__ __host__ __device__ void operator-=(float4 &a, float b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
    a.w -= b;
}

__forceinline__ __host__ __device__ float4 operator*(float4 a, float4 b)
{
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__forceinline__ __host__ __device__ float4 operator*(float4 a, float b)
{
    return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}

__forceinline__ __host__ __device__ float4 operator*(float b, float4 a)
{
    return make_float4(b * a.x, b * a.y, b * a.z, b * a.w);
}

__forceinline__ __host__ __device__ void operator*=(float4 &a, float b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
    a.w *= b;
}

__forceinline__ __host__ __device__ float4 operator/(float4 a, float4 b)
{
    return make_float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w);
}

__forceinline__ __host__ __device__ float4 operator/(float4 a, float b)
{
    return make_float4(a.x / b, a.y / b, a.z / b, a.w / b);
}

__forceinline__ __host__ __device__ float4 fmaxf(float4 a, float4 b)
{
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}

__device__ __forceinline__ float norm2(const float4 &a)
{
    return (a.x * a.x) + (a.y * a.y) + (a.z * a.z);
}

__device__ __forceinline__ int32_t getImgIdx(int32_t ix, int32_t iy, int32_t width, int32_t height)
{
    int32_t x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
    int32_t y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
    return y * width + x;
}

__device__ __forceinline__ void sort_pixel(float *keys, int *idxlist, const int n)
{
    float tmpKey;
    int tmpIdx;
    int i;
    int gap = n;
    bool swapped = true;
    while ((gap != 1) || swapped)
    {
        gap = max(1, int(gap / 1.3f));
        i = 0;
        swapped = false;
        while (i + gap < n)
        {
            if (keys[i] < keys[i + gap])
            {
                tmpKey = keys[i];
                tmpIdx = idxlist[i];
                keys[i] = keys[i + gap];
                idxlist[i] = idxlist[i + gap];
                keys[i + gap] = tmpKey;
                idxlist[i + gap] = tmpIdx;
                swapped = true;
            }
            ++i;
        }
    }
}

__device__ __forceinline__ void cholesky(float *A, int P, float *diagL)
{
    for (int i = 0; i < P; ++i)
    {
        for (int j = i; j < P; ++j)
        {
            float sum = A[i * P + j];
            for (int k = i - 1; k >= 0; --k)
                sum -= A[i * P + k] * A[j * P + k];
            if (i == j)
            {
                if (sum <= 0.f)
                    printf("ERR in cholesky: sum = %f\n", sum);
                diagL[i] = sqrtf(sum);
            }
            else
            {
                A[j * P + i] = sum / diagL[i];
            }
        }
    }
}

__device__ __forceinline__ void cholesky_fullA(float *A, int P)
{
    for (int i = 0; i < P; ++i)
    {
        for (int j = i; j < P; ++j)
        {
            float sum = A[i * P + j];
            for (int k = i - 1; k >= 0; --k)
            {
                sum -= A[i * P + k] * A[j * P + k];
            }
            if (i == j)
            {
                if (sum <= 0.f)
                    printf("ERR in cholesky\n");
                A[i * P + i] = sqrtf(sum);
            }
            else
            {
                A[j * P + i] = sum / A[i * P + i];
            }
        }
    }
}

__device__ __forceinline__ void cholesky_High(float *A, int P, float *diagL)
{
    for (int i = 0; i < P; ++i)
    {
        for (int j = i; j < P; ++j)
        {
            float sum = A[i * MAX_DESIGN_DIM + j];
            for (int k = i - 1; k >= 0; --k)
                sum -= A[i * MAX_DESIGN_DIM + k] * A[j * MAX_DESIGN_DIM + k];
            if (i == j)
            {
                if (sum <= 0.f)
                    printf("ERR in cholesky : sum = %f\n", sum);
                A[i * MAX_DESIGN_DIM + i] = sqrtf(sum);
            }
            else
            {
                A[j * MAX_DESIGN_DIM + i] = sum / A[i * MAX_DESIGN_DIM + i];
            }
        }
    }
}

__device__ __forceinline__ void inverseMatrix(float *invA, const float *A, int P)
{
    for (int i = 0; i < P; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            float sum = (i == j) ? 1.f : 0.f;
            for (int k = i - 1; k >= j; --k)
                sum -= A[i * P + k] * invA[j * P + k];
            invA[j * P + i] = sum / A[i * P + i];
        }
    }
    for (int i = P - 1; i >= 0; --i)
    {
        for (int j = 0; j <= i; ++j)
        {
            float sum = (i < j) ? 0.f : invA[j * P + i];
            for (int k = i + 1; k < P; ++k)
                sum -= A[k * P + i] * invA[j * P + k];
            invA[i * P + j] = invA[j * P + i] = sum / A[i * P + i];
        }
    }
}

__device__ __forceinline__ void inverseMatrix_High(float *invA, const float *A, int P)
{
    for (int i = 0; i < P; ++i)
    {
        for (int j = 0; j <= i; ++j)
        {
            float sum = (i == j) ? 1.f : 0.f;
            for (int k = i - 1; k >= j; --k)
                sum -= A[i * MAX_DESIGN_DIM + k] * invA[j * MAX_DESIGN_DIM + k];
            invA[j * MAX_DESIGN_DIM + i] = sum / A[i * MAX_DESIGN_DIM + i];
        }
    }
    for (int i = P - 1; i >= 0; --i)
    {
        for (int j = 0; j <= i; ++j)
        {
            float sum = (i < j) ? 0.f : invA[j * MAX_DESIGN_DIM + i];
            for (int k = i + 1; k < P; ++k)
                sum -= A[k * MAX_DESIGN_DIM + i] * invA[j * MAX_DESIGN_DIM + k];
            invA[i * MAX_DESIGN_DIM + j] = invA[j * MAX_DESIGN_DIM + i] = sum / A[i * MAX_DESIGN_DIM + i];
        }
    }
}
