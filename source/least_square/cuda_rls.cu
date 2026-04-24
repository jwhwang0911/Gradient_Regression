#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
#include "cuda_utils.cuh"

#define HALF_SERCH_WINDOW 7
#define RLS_FEAT_DIM 3

float *MRLS_accOut = NULL;
float *MRLS_weight_accOut = NULL;
int MRLS_lenAccout = 0;

__global__ void RLSKernel(const float *_grad, const float *_beta, const float *_P, float4 *_accOut, float *weights, float *_new_beta, float *_new_P, const int height, const int width, const int winSize, const int order)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
    {
        return;
    }

    const int cIdx = cy * width + cx;
    const float4 &cImg = make_float4(_grad[cIdx * 3 + 0], _grad[cIdx * 3 + 1], _grad[cIdx * 3 + 2], 0.f);

    const int Dim = MAX_DESIGN_DIM * MAX_DESIGN_DIM;
    const int OLS_FEAT_DIM = 1;
    const int REG_DIM = OLS_FEAT_DIM * order + 1;
}

std::vector<at::Tensor> cuda_rls_forward(torch::Tensor grad, at::Tensor beta, at::Tensor P, int winSize, const int height, const int width, const int channel, const int order)
{
    torch::Tensor output = torch::zeros_like(grad);
    torch::Tensor out_beta = torch::zeros_like(beta);
    torch::Tensor out_P = torch::zeros_like(P);

    const int blockDim = 16;

    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    if (MRLS_lenAccout < width * height)
    {
        if (MRLS_accOut)
            cudaFree(MRLS_accOut);
        if (MRLS_weight_accOut)
            cudaFree(MRLS_weight_accOut);

        cudaError_t cudaStatus = cudaMalloc((void **)&MRLS_accOut, width * height * sizeof(float4));
        cudaError_t cudaStatus_weight = cudaMalloc((void **)&MRLS_weight_accOut, width * height * sizeof(float));
        MRLS_lenAccout = width * height;

        if (cudaStatus != cudaSuccess || cudaStatus_weight != cudaSuccess)
        {
            printf("Err: Malloc failed - Code: %d \t Code : %d\n", cudaStatus, cudaStatus_weight);
        }
    }

    cudaMemset(MRLS_accOut, 0, width * height * sizeof(float4));
    cudaMemset(MRLS_weight_accOut, 0, width * height * sizeof(float));

    // RLSKernel<<<grid, threads>>>(
    //     grad.data<float>(),
    //     beta.data<float>(),
    //     P.data<float>(),
    //     MRLS_accOut,
    //     MRLS_weight_accOut,
    //     out_beta.data<float>(),
    //     out_P.data<float>(),
    //     height,
    //     width,
    //     winSize,
    //     order);

    return {grad, beta, P};
}