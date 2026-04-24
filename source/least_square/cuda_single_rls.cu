#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <vector>
#include "cuda_utils.cuh"

#define HALF_SERCH_WINDOW 7
#define RLS_FEAT_DIM 3

float *SRLS_accOut = NULL;
float *SRLS_weight_accOut = NULL;
int SRLS_lenAccout = 0;

__global__ void RLSSingleKernel(const float *_grad, const float *_beta, const float *_P,
                                float *SRLS_accOut, float *weights, float *_new_beta, float *_new_P, const int height, const int width, const int winSize, const int order)
{

    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    const float &cImg = _grad[cIdx];

    const int OLS_FEAT_DIM = 2;
    const int Dim = MAX_DESIGN_DIM * MAX_DESIGN_DIM;
    const int REG_DIM = OLS_FEAT_DIM * order + 1;
    // const int halfWinSize = winSize / 2;

    float P[Dim] = {
        0.f,
    };

    float Beta[MAX_DESIGN_DIM];

    for (int i = 0; i < REG_DIM; i++)
    {
        for (int j = 0; j < REG_DIM; j++)
        {
            P[i * MAX_DESIGN_DIM + j] = _P[cIdx * Dim + i * MAX_DESIGN_DIM + j];
        }
        Beta[i] = _beta[cIdx * MAX_DESIGN_DIM + i];
    }

    float bandwidth = 10.f;

    const int maxNeighbors = (2 * HALF_SERCH_WINDOW + 1) * (2 * HALF_SERCH_WINDOW + 1);
    const int halfWinSize = (2 * HALF_SERCH_WINDOW + 1) / 2;

    // Select K-Nearest Neighbors here
    int _idxList[maxNeighbors];
    float _keys[maxNeighbors];
    int knn = maxNeighbors;

    int n = 0;
    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; ++iy)
    {
        for (int ix = cx - halfWinSize; ix <= cx + halfWinSize; ++ix)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
            int idx = y * width + x;

            const float &iCol = _grad[idx];
            float dist2_col = (cImg - iCol) * (cImg - iCol);

            dist2_col = fmaxf(0.f, dist2_col);
            float weightDist = __expf(-dist2_col);

            _idxList[n] = idx;
            _keys[n] = weightDist;

            // A simple trick to bring the center pixel to the first position
            // A numerical inaccuracy may bring the center pixel into the other positions
            if ((iy == cy) && (ix == cx))
                _keys[n] += 1e-3f;
            ++n;
        }
    }

    sort_pixel(_keys, _idxList, n);

    const float lambda = 0.998;
    const float inv_lambda = 1.f / lambda;

    int testWinSize = 1;

    for (int k = 0; k < knn; k++)
    {
        int _idx = _idxList[k];
        int ix = _idx % width;
        int iy = _idx / width;
        int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
        int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);

        // int testWinSizeCurr = (abs(cx - x) > abs(cy - y)) ? abs(cx - x) : abs(cy - y);
        // if (testWinSize < testWinSizeCurr)
        // {
        //     testWinSize = testWinSizeCurr;
        // }

        int idx = y * width + x;

        float delta[MAX_DESIGN_DIM];
        float PX[MAX_DESIGN_DIM];
        float XtPX = 0.f;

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
            // dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
        }

        for (int i = 0; i < REG_DIM; i++)
        {
            float sum_px = 0.f;
            float sum_xp = 0.f;
            for (int j = 0; j < REG_DIM; j++)
            {
                sum_px += P[i * MAX_DESIGN_DIM + j] * delta[j];
                sum_xp += P[j * MAX_DESIGN_DIM + i] * delta[j];
            }
            PX[i] = sum_px;
            XtPX += sum_xp * delta[i];
        }
        float Q[MAX_DESIGN_DIM];
        for (int i = 0; i < REG_DIM; i++)
        {
            Q[i] = PX[i] / (lambda + XtPX);
        }
        float QX[Dim];
        for (int i = 0; i < REG_DIM; i++)
        {
            for (int j = 0; j < REG_DIM; j++)
            {
                QX[i * MAX_DESIGN_DIM + j] = Q[i] * delta[j];
            }
        }

        float tmp[Dim];
        for (int i = 0; i < REG_DIM; i++)
        {
            for (int j = 0; j < REG_DIM; j++)
            {
                float sum = 0.f;
                for (int t = 0; t < REG_DIM; t++)
                {
                    sum += QX[i * MAX_DESIGN_DIM + t] * P[t * MAX_DESIGN_DIM + j];
                }
                tmp[i * MAX_DESIGN_DIM + j] = sum;
            }
        }

        for (int i = 0; i < REG_DIM; i++)
        {
            for (int j = 0; j < REG_DIM; j++)
            {
                P[i * MAX_DESIGN_DIM + j] = inv_lambda * (P[i * MAX_DESIGN_DIM + j] - tmp[i * MAX_DESIGN_DIM + j]);
            }
        }

        float tmpOut = 0.f;
        for (int j = 0; j < REG_DIM; j++)
        {
            tmpOut += Beta[j] * delta[j];
        }
        const float &iImg = _grad[idx];

        float err = iImg - tmpOut;

        for (int i = 0; i < REG_DIM; i++)
        {
            Beta[i] = Beta[i] + Q[i] * err;
        }
    }

    for (int iy = cy - testWinSize; iy <= cy + testWinSize; ++iy)
    {
        for (int ix = cx - testWinSize; ix <= cx + testWinSize; ++ix)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
            int idx = y * width + x;
            float delta[MAX_DESIGN_DIM];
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

            float out_color = 0.f;
            for (int i = 0; i < REG_DIM; ++i)
            {
                out_color += Beta[i] * delta[i];
            }

            float distX2 = (cx - x) * (cx - x);
            float distY2 = (cy - y) * (cy - y);

            float weight = __expf(-(distX2 + distY2) / (2.f * bandwidth));
            // float weight = 1.f;
            atomicAdd(&SRLS_accOut[idx], weight * out_color);
            atomicAdd(&weights[idx], weight);
        }
    }

    for (int i = 0; i < RLS_FEAT_DIM; ++i)
    {
        for (int j = 0; j < RLS_FEAT_DIM; ++j)
        {
            _new_P[cIdx * Dim + i * RLS_FEAT_DIM + j] = P[i * RLS_FEAT_DIM + j];
        }
        _new_beta[cIdx * RLS_FEAT_DIM + i] = Beta[i];
    }
}

__global__ void SingleRLSFinalizeKernel(float *_accOut, float *_accWeight, float *_output, int height, int width)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);

    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    float accCol = _accOut[cIdx];
    float accWeight = _accWeight[cIdx];

    if (accCol == 0.f || accWeight == 0.f)
    {
        _output[cIdx] = 0.f;
    }
    else
    {
        float invW = 1.f / accWeight;
        _output[cIdx] = invW * accCol;
    }
    // _output[cIdx] = accCol;
}

__global__ void RLSSingleKernel_copy(const float *_grad, const float *_beta, const float *_P,
                                     float *SRLS_accOut, float *weights, float *_new_beta, float *_new_P, const int height, const int width, const int winSize, const int order)
{
    const int cx = IMAD(blockDim.x, blockIdx.x, threadIdx.x);
    const int cy = IMAD(blockDim.y, blockIdx.y, threadIdx.y);
    if (cx >= width || cy >= height)
        return;

    const int cIdx = cy * width + cx;

    const float &cImg = _grad[cIdx];

    const int Dim = MAX_DESIGN_DIM * MAX_DESIGN_DIM;
    const int OLS_FEAT_DIM = 2;
    const int REG_DIM = OLS_FEAT_DIM * order + 1;
    const int halfWinSize = winSize / 2;

    float bandwidth = (float)halfWinSize / 10;

    float P[Dim] = {
        0.f,
    };

    float Beta[MAX_DESIGN_DIM];

    for (int i = 0; i < REG_DIM; i++)
    {
        for (int j = 0; j < REG_DIM; j++)
        {
            P[i * MAX_DESIGN_DIM + j] = _P[cIdx * Dim + i * MAX_DESIGN_DIM + j];
        }
        Beta[i] = _beta[cIdx * MAX_DESIGN_DIM + i];
    }

    const float lambda = 0.998;
    const float inv_lambda = 1.f / lambda;

    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; iy++)
    {
        for (int ix = cx - halfWinSize; ix <= cx + halfWinSize; ix++)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
            int idx = y * width + x;

            float delta[MAX_DESIGN_DIM];
            float PX[MAX_DESIGN_DIM];
            float XtPX = 0.f;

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
                // dist_ref += sqrt(delta[2 * t + 1] * delta[2 * t + 1] + delta[2 * t + 2] * delta[2 * t + 2]) / fmaxf(1e-4, 2.f * bandwidth * bandwidth);
            }

            for (int i = 0; i < REG_DIM; i++)
            {
                float sum_px = 0.f;
                float sum_xp = 0.f;
                for (int j = 0; j < REG_DIM; j++)
                {
                    sum_px += P[i * MAX_DESIGN_DIM + j] * delta[j];
                    sum_xp += P[j * MAX_DESIGN_DIM + i] * delta[j];
                }
                PX[i] = sum_px;
                XtPX += sum_xp * delta[i];
            }
            float Q[MAX_DESIGN_DIM];
            for (int i = 0; i < REG_DIM; i++)
            {
                Q[i] = PX[i] / (lambda + XtPX);
            }
            float QX[Dim];
            for (int i = 0; i < REG_DIM; i++)
            {
                for (int j = 0; j < REG_DIM; j++)
                {
                    QX[i * MAX_DESIGN_DIM + j] = Q[i] * delta[j];
                }
            }

            float tmp[Dim];
            for (int i = 0; i < REG_DIM; i++)
            {
                for (int j = 0; j < REG_DIM; j++)
                {
                    float sum = 0.f;
                    for (int t = 0; t < REG_DIM; t++)
                    {
                        sum += QX[i * MAX_DESIGN_DIM + t] * P[t * MAX_DESIGN_DIM + j];
                    }
                    tmp[i * MAX_DESIGN_DIM + j] = sum;
                }
            }

            for (int i = 0; i < REG_DIM; i++)
            {
                for (int j = 0; j < REG_DIM; j++)
                {
                    P[i * MAX_DESIGN_DIM + j] = inv_lambda * (P[i * MAX_DESIGN_DIM + j] - tmp[i * MAX_DESIGN_DIM + j]);
                }
            }

            float tmpOut = 0.f;
            for (int j = 0; j < REG_DIM; j++)
            {
                tmpOut += Beta[j] * delta[j];
            }
            const float &iImg = _grad[idx];

            float err = iImg - tmpOut;

            for (int i = 0; i < REG_DIM; i++)
            {
                Beta[i] = Beta[i] + Q[i] * err;
            }
        }
    }

    for (int iy = cy - halfWinSize; iy <= cy + halfWinSize; iy++)
    {
        for (int ix = cx - halfWinSize; ix <= cx + halfWinSize; ix++)
        {
            int x = (ix >= width) ? 2 * width - 2 - ix : abs(ix);
            int y = (iy >= height) ? 2 * height - 2 - iy : abs(iy);
            int idx = y * width + x;
            float delta[MAX_DESIGN_DIM];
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

            float out_color = 0.f;
            for (int i = 0; i < REG_DIM; ++i)
            {
                out_color += Beta[i] * delta[i];
            }

            float weight = __expf(-(dist_ref) / (2.f * bandwidth));
            // float weight = 1.f;
            atomicAdd(&SRLS_accOut[idx], weight * out_color);
            atomicAdd(&weights[idx], weight);
        }
    }

    printf("HERE");

    for (int i = 0; i < REG_DIM; i++)
    {
        for (int j = 0; j < REG_DIM; j++)
        {
            _new_P[i * MAX_DESIGN_DIM + j] = P[cIdx * Dim + i * MAX_DESIGN_DIM + j];
        }
        _new_beta[i] = Beta[cIdx * MAX_DESIGN_DIM + i];
    }
}

std::vector<at::Tensor> cuda_single_rls_forward(torch::Tensor grad, at::Tensor beta, at::Tensor P, int winSize, const int height, const int width, const int channel, const int order)
{
    torch::Tensor output = torch::zeros_like(grad);
    torch::Tensor out_beta = torch::zeros_like(beta);
    torch::Tensor out_P = torch::zeros_like(P);

    const int blockDim = 16;

    dim3 threads(blockDim, blockDim);
    dim3 grid(iDivUp(width, blockDim), iDivUp(height, blockDim));

    if (SRLS_lenAccout < width * height)
    {
        if (SRLS_accOut)
            cudaFree(SRLS_accOut);
        if (SRLS_weight_accOut)
            cudaFree(SRLS_weight_accOut);
        cudaError_t cudaStatus = cudaMalloc((void **)&SRLS_accOut, width * height * sizeof(float));
        cudaError_t cudaStatus_weight = cudaMalloc((void **)&SRLS_weight_accOut, width * height * sizeof(float));
        SRLS_lenAccout = width * height;

        if (cudaStatus != cudaSuccess || cudaStatus_weight != cudaSuccess)
        {
            printf("Err: Malloc failed - Code: %d \t Code : %d\n", cudaStatus, cudaStatus_weight);
        }
    }

    cudaMemset(SRLS_accOut, 0, width * height * sizeof(float));
    cudaMemset(SRLS_weight_accOut, 0, width * height * sizeof(float));

    RLSSingleKernel_copy<<<grid, threads>>>(grad.data<float>(),
                                            beta.data<float>(),
                                            P.data<float>(),
                                            SRLS_accOut,
                                            SRLS_weight_accOut,
                                            out_beta.data<float>(),
                                            out_P.data<float>(),
                                            height,
                                            width,
                                            winSize,
                                            order);

    SingleRLSFinalizeKernel<<<grid, threads>>>(SRLS_accOut, SRLS_weight_accOut, output.data<float>(), height, width);

    return {output, out_beta, out_P};
}
