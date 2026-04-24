#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
#include "cuda_utils.cuh"

float4 *g_accOut = NULL;
int g_lenAccOut = 0;
int g_lenAccNums = 0;

__global__ void WlsKernel(const float *_grad, float4 *_accOut, int height, int width, int order, int winSize)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    // if (_grad[cIdx * 3 + 0] == 0.f && _grad[cIdx * 3 + 1] == 0.f && _grad[cIdx * 3 + 2] == 0.f)
    // {
    //     return;
    // }

    const int nPix = width * height;
    const int halfWinSize = winSize / 2;

    const int OLS_FEAT_DIM = 2;
    const int P = (OLS_FEAT_DIM)*order + 1;

    float delta[MAX_DESIGN_DIM];
    float A[MAX_DESIGN_DIM * MAX_DESIGN_DIM] = {0.f};
    float4 XtB[MAX_DESIGN_DIM];
    for (int i = 0; i < P; ++i)
    {
        XtB[i] = make_float4(0.f, 0.f, 0.f, 0.f);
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

            if (_grad[idx * 3 + 0] == 0.f && _grad[idx * 3 + 1] == 0.f && _grad[idx * 3 + 2] == 0.f)
            {
                continue;
            }

            valid_datas += 1;

            const float4 &igrad = make_float4(
                _grad[idx * 3 + 0], _grad[idx * 3 + 1], _grad[idx * 3 + 2], 0.f);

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

    float4 beta[MAX_DESIGN_DIM];

    for (int i = 0; i < P; ++i)
    {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < P; ++j)
        {
            sum += invA[i * MAX_DESIGN_DIM + j] * XtB[j];
        }
        beta[i] = sum;
    }

    // const float4 &cInGrad = make_float4(_grad[cIdx * 3 + 0], _grad[cIdx * 3 + 1], _grad[cIdx * 3 + 2], 0.f);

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
                delta[2 * t + 1] = std::pow(distX, t + 1);
                delta[2 * t + 2] = std::pow(distY, t + 1);
                dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
            }

            // float dist_ref = sqrt(distX * distX + distY * distY) / fmaxf(1e-4f, 2.f * bandwidth * bandwidth);

            float weight = __expf(-dist_ref);

            float4 olsOut = make_float4(0.f, 0.f, 0.f, 0.f);

            for (int i = 0; i < P; ++i)
            {
                olsOut.x += delta[i] * beta[i].x;
                olsOut.y += delta[i] * beta[i].y;
                olsOut.z += delta[i] * beta[i].z;
            }
            // float equiv_kernel = 0.f;
            // for (int row = 0; row < P; row++)
            //     for (int col = 0; col < P; col++)
            //         equiv_kernel += delta[row] * invA[row * MAX_DESIGN_DIM + col] * delta[col];

            atomicAdd(&_accOut[idx].x, weight * olsOut.x);
            atomicAdd(&_accOut[idx].y, weight * olsOut.y);
            atomicAdd(&_accOut[idx].z, weight * olsOut.z);
            atomicAdd(&_accOut[idx].w, weight);
        }
    }
}

__global__ void FinalizeKernel(float4 *_accOut, float *_output, int height, int width)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);

    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    float4 accCol = _accOut[cIdx];

    if (accCol.x == 0.f && accCol.y == 0.f && accCol.z == 0.f)
    {
        _output[cIdx * 3 + 0] = 0.f;
        _output[cIdx * 3 + 1] = 0.f;
        _output[cIdx * 3 + 2] = 0.f;
    }
    else
    {
        float invW = 1.f / accCol.w;
        _output[cIdx * 3 + 0] = invW * accCol.x;
        _output[cIdx * 3 + 1] = invW * accCol.y;
        _output[cIdx * 3 + 2] = invW * accCol.z;

        // _output[cIdx * 3 + 0] = invW;
        // _output[cIdx * 3 + 1] = invW;
        // _output[cIdx * 3 + 2] = invW;
    }
}

at::Tensor cuda_wls_forward(at::Tensor grad, int order, int winSize, int height, int width, int channel)
{
    // | Initialization Input and Output

    torch::Tensor output = torch::zeros_like(grad);

    // | Kernel function
    const int blockDim = 16;
    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    if (2 * order + 1 > MAX_DESIGN_DIM)
    {
        printf("To high order %d out of %d", order, MAX_DESIGN_DIM);
    }

    if (g_lenAccOut < width * height)
    {
        if (g_accOut)
            cudaFree(g_accOut);
        cudaError_t cudaStatus = cudaMalloc((void **)&g_accOut, width * height * sizeof(float4));
        g_lenAccOut = width * height;

        if (cudaStatus != cudaSuccess)
        {
            printf("Err: Malloc failed - Code: %d\n", cudaStatus);
        }
    }

    cudaMemset(g_accOut, 0, width * height * sizeof(float4));

    WlsKernel<<<grid, threads>>>(
        grad.data<float>(),
        g_accOut,
        height, width, order, winSize);

    FinalizeKernel<<<grid, threads>>>(g_accOut, output.data<float>(), height, width);

    return output;
}

__global__ void InvVarKernel(const float *_grad, const float *_variance, float4 *_accOut, int height, int width, int order, int winSize)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    // if (_grad[cIdx * 3 + 0] == 0.f && _grad[cIdx * 3 + 1] == 0.f && _grad[cIdx * 3 + 2] == 0.f)
    // {
    //     return;
    // }

    const int nPix = width * height;
    const int halfWinSize = winSize / 2;
    const int OLS_FEAT_DIM = 2;

    const int P = (OLS_FEAT_DIM)*order + 1;

    float delta[MAX_DESIGN_DIM];
    float A[MAX_DESIGN_DIM * MAX_DESIGN_DIM] = {0.f};
    float4 XtB[MAX_DESIGN_DIM];
    for (int i = 0; i < P; ++i)
    {
        XtB[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    float bandwidth = (float)halfWinSize / 10;
    int valid_datas = 0;
    // float4 accumVariances = make_float4(0.f, 0.f, 0.f, 0.f);

    const float cVar = 1.f / 3.f * sqrt(_variance[cIdx * 3 + 0] * _variance[cIdx * 3 + 0] + _variance[cIdx * 3 + 1] * _variance[cIdx * 3 + 1] + _variance[cIdx * 3 + 2] * _variance[cIdx * 3 + 2]);

    // | Building Kernel
    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; iy++)
    {
        for (int ix = cx - halfWinSize; ix <= cx + halfWinSize; ix++)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
            int idx = y * width + x;

            if (_grad[idx * 3 + 0] == 0.f && _grad[idx * 3 + 1] == 0.f && _grad[idx * 3 + 2] == 0.f)
            {
                continue;
            }

            valid_datas += 1;

            const float4 &igrad = make_float4(
                _grad[idx * 3 + 0], _grad[idx * 3 + 1], _grad[idx * 3 + 2], 0.f);
            // const float4 &iVar = make_float4(
            //     1 / fmaxf(_variance[idx * 3 + 0], 1e-7f), 1 / fmaxf(_variance[idx * 3 + 1], 1e-7f), 1 / fmaxf(_variance[idx * 3 + 2], 1e-7f), 1.f);

            const float iVar = 1.f / 3.f * sqrt(_variance[idx * 3 + 0] * _variance[idx * 3 + 0] + _variance[idx * 3 + 1] * _variance[idx * 3 + 1] + _variance[idx * 3 + 2] * _variance[idx * 3 + 2]);
            const float inversevariance = 1 / fmaxf(iVar + cVar, 1e-4);

            float distX = (x - cx);
            float distY = (y - cy);

            delta[0] = 1.f;
            float dist_ref = 0.f;
            int factorial_order = 1;
            for (int t = 0; t < order; t++)
            {
                factorial_order *= t + 1;
                delta[2 * t + 1] = std::pow(distX, t + 1) / (factorial_order);
                delta[2 * t + 2] = std::pow(distY, t + 1) / (factorial_order);
                dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
            }

            float weight = __expf(-dist_ref) * inversevariance;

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

    float4 beta[MAX_DESIGN_DIM];

    for (int i = 0; i < P; ++i)
    {
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < P; ++j)
        {
            sum += invA[i * MAX_DESIGN_DIM + j] * XtB[j];
        }
        beta[i] = sum;
    }

    // const float4 &cInGrad = make_float4(_grad[idx * 3 + 0], _grad[cIdx * 3 + 1], _grad[cIdx * 3 + 2], 0.f);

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
            int factorial_order = 1;

            const float iVar = 1.f / 3.f * sqrt(_variance[idx * 3 + 0] * _variance[idx * 3 + 0] + _variance[idx * 3 + 1] * _variance[idx * 3 + 1] + _variance[idx * 3 + 2] * _variance[idx * 3 + 2]);
            const float inversevariance = 1 / fmaxf(iVar + cVar, 1e-7);
            // float dist_ref = sqrt(distX * distX + distY * distY) / fmaxf(1e-4f, 2.f * bandwidth * bandwidth);

            float weight = __expf(-dist_ref) * inversevariance;

            float4 olsOut = make_float4(0.f, 0.f, 0.f, 0.f);

            for (int i = 0; i < P; ++i)
            {
                olsOut.x += delta[i] * beta[i].x;
                olsOut.y += delta[i] * beta[i].y;
                olsOut.z += delta[i] * beta[i].z;
            }
            // float equiv_kernel = 0.f;
            // for (int row = 0; row < P; row++)
            //     for (int col = 0; col < P; col++)
            //         equiv_kernel += delta[row] * invA[row * MAX_DESIGN_DIM + col] * delta[col];

            atomicAdd(&_accOut[idx].x, weight * olsOut.x);
            atomicAdd(&_accOut[idx].y, weight * olsOut.y);
            atomicAdd(&_accOut[idx].z, weight * olsOut.z);
            atomicAdd(&_accOut[idx].w, weight);
        }
    }
}

at::Tensor cuda_inv_var_wls(at::Tensor grad, at::Tensor variance, int order, int winSize, int height, int width, int channel)
{
    // | Initialization Input and Output

    torch::Tensor output = torch::zeros_like(grad);

    // | Kernel function
    const int blockDim = 16;
    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    if (2 * order + 1 > MAX_DESIGN_DIM)
    {
        printf("To high order %d out of %d", order, MAX_DESIGN_DIM);
    }

    if (g_lenAccOut < width * height)
    {
        if (g_accOut)
            cudaFree(g_accOut);
        cudaError_t cudaStatus = cudaMalloc((void **)&g_accOut, width * height * sizeof(float4));
        g_lenAccOut = width * height;

        if (cudaStatus != cudaSuccess)
        {
            printf("Err: Malloc failed - Code: %d\n", cudaStatus);
        }
    }

    cudaMemset(g_accOut, 0, width * height * sizeof(float4));

    InvVarKernel<<<grid, threads>>>(
        grad.data<float>(),
        variance.data<float>(),
        g_accOut,
        height, width, order, winSize);

    FinalizeKernel<<<grid, threads>>>(g_accOut, output.data<float>(), height, width);

    return output;
}

__global__ void filter(
    const float *input_grad,
    const float *input_primal,
    float *output,
    int height,
    int width,
    int iter)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;
    const int cIdx = cy * width + cx;

    float eps = 1e-10;
    float sigma_d = 0.1;
    float kernel[] = {3.f / 8, 1.f / 4, 1.f / 16};

    int stride = pow(2, iter);

    float4 param = make_float4((float)input_primal[cIdx * 3 + 0], (float)input_primal[cIdx * 3 + 1], (float)input_primal[cIdx * 3 + 2], 0.0);
    float w_sum = 0.0f;
    float4 filtered_grad = make_float4(0.0, 0.0, 0.0, 0.0);
    int r = 2;
    for (int y = -r; y <= r; ++y)
    {
        for (int x = -r; x <= r; ++x)
        {

            int offset[2] = {x * stride, y * stride};
            int iy = cy + offset[1];
            int ix = cx + offset[0];

            if (ix < 0 || ix >= width || iy < 0 || iy >= height)
                continue;

            int idx = iy * width + ix;
            float4 grad_neighbor = make_float4((float)input_grad[idx * 3 + 0], (float)input_grad[idx * 3 + 1], (float)input_grad[idx * 3 + 2], 0.0);
            float4 param_neighbor = make_float4((float)input_primal[idx * 3 + 0], (float)input_primal[idx * 3 + 1], (float)input_primal[idx * 3 + 2], 0.0);
            float dist2_param = sqrt(norm2(param - param_neighbor));
            float w_l = exp(-dist2_param / (sigma_d + eps));
            float h = kernel[abs(x)] * kernel[abs(y)];
            float w = h * w_l;

            filtered_grad += grad_neighbor * w;
            w_sum += w;
        }
    }

    filtered_grad = filtered_grad / w_sum;

    output[cIdx * 3 + 0] = filtered_grad.x;
    output[cIdx * 3 + 1] = filtered_grad.y;
    output[cIdx * 3 + 2] = filtered_grad.z;
}

__global__ void filter1D(
    const float *input_grad,
    const float *input_primal,
    float *output,
    int height,
    int width,
    int iter)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;
    const int cIdx = cy * width + cx;

    float eps = 1e-30;
    float sigma_d = 0.1;
    float kernel[] = {3.0 / 8, 1.0 / 4, 1.0 / 16};

    int stride = pow(2, iter);
    float param = (float)input_primal[cIdx];

    float w_sum = 0.0f;
    float filtered_grad = 0.f;
    int r = 2;
    for (int y = -r; y <= r; ++y)
    {
        for (int x = -r; x <= r; ++x)
        {
            int offset[2] = {x * stride, y * stride};
            int iy = cy + offset[1];
            int ix = cx + offset[0];
            if (ix < 0 || ix >= width || iy < 0 || iy >= height)
                continue;

            int idx = iy * width + ix;
            float grad_neighbor = input_grad[idx];
            float param_neighbor = (float)input_primal[idx];

            float diff_param = (param - param_neighbor);

            float w_l = exp(-sqrt(diff_param * diff_param) / (sigma_d + eps));

            float h = kernel[abs(x)] * kernel[abs(y)];
            float w = w_l * h;

            filtered_grad += w * (float)grad_neighbor;
            w_sum += w;
        }
    }

    filtered_grad = filtered_grad / w_sum;

    output[cIdx] = filtered_grad;
}

at::Tensor cuda_spatiotemp_3D(at::Tensor grad, at::Tensor curr_param, int order, int winSize, int height, int width, int channel, int iteration)
{
    // | Initialization Input and Output

    torch::Tensor output = torch::zeros_like(grad);

    // | Kernel function
    const int blockDim = 16;
    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    filter<<<grid, threads>>>(
        grad.data<float>(),
        curr_param.data<float>(),
        output.data<float>(),
        height,
        width,
        iteration);

    return output;
}

at::Tensor cuda_spatiotemp_1D(at::Tensor grad, at::Tensor curr_param, int order, int winSize, int height, int width, int channel, int iteration)
{
    // | Initialization Input and Output

    torch::Tensor output = torch::zeros_like(grad);

    // | Kernel function
    const int blockDim = 16;
    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    filter1D<<<grid, threads>>>(
        grad.data<float>(),
        curr_param.data<float>(),
        output.data<float>(),
        height,
        width,
        iteration);

    return output;
}