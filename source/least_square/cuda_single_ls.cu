#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
#include "cuda_utils.cuh"

float *g_single_accOut = NULL;
float *g_single_weight = NULL;
int g_single_lenAccOut = 0;

__global__ void WlsSingleKernel(
    const float *_grad, float *_accOut, float *_accWeight, int height, int width, int order, int winSize)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    const int nPix = width * height;
    const int halfWinSize = winSize / 2;
    const int OLS_FEAT_DIM = 1;

    const int P = (OLS_FEAT_DIM)*order + 1;

    float delta[MAX_DESIGN_DIM];
    float A[MAX_DESIGN_DIM * MAX_DESIGN_DIM] = {0.f};
    float XtB[MAX_DESIGN_DIM];
    for (int i = 0; i < P; ++i)
    {
        XtB[i] = 0.f;
    }

    float bandwidth = (float)halfWinSize / 10;
    int valid_datas = 0;

    // | Building Kernel
    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; iy++)
    {
        for (int ix = cx - halfWinSize; ix <= cx + halfWinSize; ix++)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
            int idx = y * width + x;

            if (_grad[idx] == 0.f)
            {
                continue;
            }

            valid_datas += 1;

            const float &igrad = _grad[idx];

            float distX = (x - cx);
            float distY = (y - cy);

            delta[0] = 1.f;
            float dist_ref = 0.f;
            float factorial_order = 1.f;
            for (int t = 0; t < order; t++)
            {
                factorial_order *= (t + 1);
                delta[2 * t + 1] = std::pow(distX, t + 1) / factorial_order;
                delta[2 * t + 2] = std::pow(distY, t + 1) / factorial_order;
                dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
            }

            float weight = __expf(-dist_ref);

            for (int row = 0; row < P; ++row)
            {
                for (int col = row; col < P; ++col)
                {
                    A[row * MAX_DESIGN_DIM + col] += weight * delta[row] * delta[col];
                }
            }
            // XtB
            for (int i = 0; i < P; ++i)
                XtB[i] += weight * delta[i] * igrad;
        }
    }

    if (valid_datas < P)
    {
        return;
    }

    for (int row = 0; row < P; ++row)
        A[row * MAX_DESIGN_DIM + row] += OLS_EP;

    float diagL[MAX_DESIGN_DIM];

    cholesky_High(A, P, diagL);

    float invA[MAX_DESIGN_DIM * MAX_DESIGN_DIM] = {0.f};

    inverseMatrix_High(invA, A, P);

    float beta[MAX_DESIGN_DIM];

    for (int i = 0; i < P; ++i)
    {
        float sum = 0.f;
        for (int j = 0; j < P; ++j)
        {
            sum += invA[i * MAX_DESIGN_DIM + j] * XtB[j];
        }
        beta[i] = sum;
    }

    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; iy++)
    {
        for (int ix = cx - halfWinSize; ix < cx + halfWinSize; ix++)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);

            int idx = y * width + x;

            float distX = x - cx;
            float distY = y - cy;

            delta[0] = 1.f;
            float dist_ref = 0.f;
            float factorial_order = 1.f;
            for (int t = 0; t < order; t++)
            {
                factorial_order *= (t + 1);
                delta[2 * t + 1] = std::pow(distX, t + 1) / factorial_order;
                delta[2 * t + 2] = std::pow(distY, t + 1) / factorial_order;
                dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
            }

            // float dist_ref = sqrt(distX * distX + distY * distY) / fmaxf(1e-4f, 2.f * bandwidth * bandwidth);

            float weight = __expf(-dist_ref);

            float olsOut = 0.f;

            for (int i = 0; i < P; ++i)
            {
                olsOut += delta[i] * beta[i];
            }
            // float equiv_kernel = 0.f;
            // for (int row = 0; row < P; row++)
            //     for (int col = 0; col < P; col++)
            //         equiv_kernel += delta[row] * invA[row * MAX_DESIGN_DIM + col] * delta[col];

            atomicAdd(&_accOut[idx], weight * olsOut);
            atomicAdd(&_accWeight[idx], weight);
        }
    }
}

__global__ void WlsSingleInvVarKernel(
    const float *_grad, const float *_variance, float *_accOut, float *_accWeight, int height, int width, int order, int winSize)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    if (_grad[cIdx] == 0.f)
    {
        return;
    }

    const int nPix = width * height;
    const int halfWinSize = winSize / 2;
    const int OLS_FEAT_DIM = 1;

    const int P = (OLS_FEAT_DIM)*order + 1;

    // printf("%d\n", MAX_DESIGN_DIM);
    // printf("%d\n", P);

    float delta[MAX_DESIGN_DIM];
    float A[MAX_DESIGN_DIM * MAX_DESIGN_DIM] = {0.f};
    float XtB[MAX_DESIGN_DIM];
    for (int i = 0; i < P; ++i)
    {
        XtB[i] = 0.f;
    }

    const float cVar = _variance[cIdx];

    float bandwidth = (float)halfWinSize / 10;
    int valid_datas = 0;

    // | Building Kernel
    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; iy++)
    {
        for (int ix = cx - halfWinSize; ix <= cx + halfWinSize; ix++)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
            int idx = y * width + x;

            if (_grad[idx] == 0.f)
            {
                continue;
            }

            valid_datas += 1;

            const float &igrad = _grad[idx];
            const float &iVar = _variance[idx];

            const float inverseVariance = 1 / fmaxf(iVar + cVar, 1e-7);

            float distX = (x - cx);
            float distY = (y - cy);

            delta[0] = 1.f;
            float dist_ref = 0.f;
            float factorial_order = 1.f;
            for (int t = 0; t < order; t++)
            {
                factorial_order *= (t + 1);
                delta[2 * t + 1] = std::pow(distX, t + 1) / factorial_order;
                delta[2 * t + 2] = std::pow(distY, t + 1) / factorial_order;
                dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
            }

            float weight = __expf(-dist_ref) * inverseVariance;

            for (int row = 0; row < P; ++row)
            {
                for (int col = row; col < P; ++col)
                {
                    A[row * MAX_DESIGN_DIM + col] += weight * delta[row] * delta[col];
                }
            }
            // XtB
            for (int i = 0; i < P; ++i)
                XtB[i] += weight * delta[i] * igrad;
        }
    }

    if (valid_datas < P)
    {
        return;
    }

    for (int row = 0; row < P; ++row)
        A[row * MAX_DESIGN_DIM + row] += OLS_EP;

    float diagL[MAX_DESIGN_DIM];

    cholesky_High(A, P, diagL);

    float invA[MAX_DESIGN_DIM * MAX_DESIGN_DIM] = {0.f};

    inverseMatrix_High(invA, A, P);

    float beta[MAX_DESIGN_DIM];

    for (int i = 0; i < P; ++i)
    {
        float sum = 0.f;
        for (int j = 0; j < P; ++j)
        {
            sum += invA[i * MAX_DESIGN_DIM + j] * XtB[j];
        }
        beta[i] = sum;
    }

    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; iy++)
    {
        for (int ix = cx - halfWinSize; ix < cx + halfWinSize; ix++)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);

            int idx = y * width + x;

            float distX = x - cx;
            float distY = y - cy;

            const float &iVar = _variance[idx];

            const float inverseVariance = 1 / fmaxf(iVar + cVar, 1e-7);

            delta[0] = 1.f;
            float dist_ref = 0.f;
            float factorial_order = 1.f;
            for (int t = 0; t < order; t++)
            {
                factorial_order *= (t + 1);
                delta[2 * t + 1] = std::pow(distX, t + 1) / factorial_order;
                delta[2 * t + 2] = std::pow(distY, t + 1) / factorial_order;
                dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
            }
            // float dist_ref = sqrt(distX * distX + distY * distY) / fmaxf(1e-4f, 2.f * bandwidth * bandwidth);

            float weight = __expf(-dist_ref) * inverseVariance;

            float olsOut = 0.f;

            for (int i = 0; i < P; ++i)
            {
                olsOut += delta[i] * beta[i];
            }
            // float equiv_kernel = 0.f;
            // for (int row = 0; row < P; row++)
            //     for (int col = 0; col < P; col++)
            //         equiv_kernel += delta[row] * invA[row * MAX_DESIGN_DIM + col] * delta[col];

            atomicAdd(&_accOut[idx], weight * olsOut);
            atomicAdd(&_accWeight[idx], weight);
        }
    }
}

__global__ void SingleFinalizeKernel(float *_accOut, float *_accWeight, float *_output, int height, int width)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);

    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    float accCol = _accOut[cIdx];
    float accWeight = _accWeight[cIdx];

    if (accCol == 0.f)
    {
        _output[cIdx] = 0.f;
    }
    else
    {
        float invW = 1.f / accWeight;
        _output[cIdx] = invW * accCol;
    }
}

at::Tensor cuda_wls_single_forward(at::Tensor grad, int order, int winSize, int height, int width, int channel)
{

    torch::Tensor output = torch::zeros_like(grad);

    // | Kernel function
    const int blockDim = 16;
    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    if (2 * order + 1 > MAX_DESIGN_DIM)
    {
        printf("To high order %d out of %d", order, MAX_DESIGN_DIM);
    }

    if (g_single_lenAccOut < width * height)
    {
        if (g_single_accOut)
            cudaFree(g_single_accOut);
        if (g_single_weight)
            cudaFree(g_single_weight);
        cudaError_t cudaStatus = cudaMalloc((void **)&g_single_accOut, width * height * sizeof(float));
        cudaError_t cudaStatus_weight = cudaMalloc((void **)&g_single_weight, width * height * sizeof(float));
        g_single_lenAccOut = width * height;

        if (cudaStatus != cudaSuccess || cudaStatus_weight != cudaSuccess)
        {
            printf("Err: Malloc failed - Code: %d \t Code : %d\n", cudaStatus, cudaStatus_weight);
        }
    }

    cudaMemset(g_single_accOut, 0, width * height * sizeof(float));
    cudaMemset(g_single_weight, 0, width * height * sizeof(float));

    WlsSingleKernel<<<grid, threads>>>(
        grad.data<float>(),
        g_single_accOut,
        g_single_weight,
        height,
        width, order, winSize);

    SingleFinalizeKernel<<<grid, threads>>>(
        g_single_accOut,
        g_single_weight,
        output.data<float>(),
        height,
        width);

    return output;
}

at::Tensor cuda_single_inv_var_wls(at::Tensor grad, at::Tensor variance, int order, int winSize, int height, int width, int channel)
{

    torch::Tensor output = torch::zeros_like(grad);

    // | Kernel function
    const int blockDim = 16;
    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    if (2 * order + 1 > MAX_DESIGN_DIM)
    {
        printf("To high order %d out of %d", order, MAX_DESIGN_DIM);
    }

    if (g_single_lenAccOut < width * height)
    {
        if (g_single_accOut)
            cudaFree(g_single_accOut);
        if (g_single_weight)
            cudaFree(g_single_weight);
        cudaError_t cudaStatus = cudaMalloc((void **)&g_single_accOut, width * height * sizeof(float));
        cudaError_t cudaStatus_weight = cudaMalloc((void **)&g_single_weight, width * height * sizeof(float));
        g_single_lenAccOut = width * height;

        if (cudaStatus != cudaSuccess || cudaStatus_weight != cudaSuccess)
        {
            printf("Err: Malloc failed - Code: %d \t Code : %d\n", cudaStatus, cudaStatus_weight);
        }
    }

    cudaMemset(g_single_accOut, 0, width * height * sizeof(float));
    cudaMemset(g_single_weight, 0, width * height * sizeof(float));

    WlsSingleInvVarKernel<<<grid, threads>>>(
        grad.data<float>(),
        variance.data<float>(),
        g_single_accOut,
        g_single_weight,
        height,
        width, order, winSize);

    SingleFinalizeKernel<<<grid, threads>>>(
        g_single_accOut,
        g_single_weight,
        output.data<float>(),
        height,
        width);

    return output;
}