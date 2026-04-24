#include <torch/extension.h>
#include <vector>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
    CHECK_CUDA(x);     \
    CHECK_CONTIGUOUS(x)

at::Tensor cuda_wls_forward(at::Tensor grad, int order, int winSize, int height, int width, int channel);
at::Tensor cuda_inv_var_wls(at::Tensor grad, at::Tensor variance, int order, int win_size, int height, int width, int channel);
at::Tensor cuda_wls_single_forward(at::Tensor grad, int order, int winSize, int height, int width, int channel);
at::Tensor cuda_single_inv_var_wls(at::Tensor grad, at::Tensor variance, int order, int win_size, int height, int width, int channel);
std::vector<at::Tensor> cuda_rls_forward(torch::Tensor grad, at::Tensor beta, at::Tensor P, int winSize, const int height, const int width, const int channel, const int order);
std::vector<at::Tensor> cuda_single_rls_forward(torch::Tensor grad, at::Tensor beta, at::Tensor P, int winSize, const int height, const int width, const int channel, const int order);

at::Tensor cuda_spatiotemp_1D(at::Tensor grad, at::Tensor curr_param, int order, int winSize, int height, int width, int channel, int iteration);
at::Tensor cuda_spatiotemp_3D(at::Tensor grad, at::Tensor curr_param, int order, int winSize, int height, int width, int channel, int iteration);

at::Tensor least_squares_forward(
    at::Tensor grad,
    int order,
    int winSize)
{
    CHECK_INPUT(grad);

    torch::IntList input_shape = grad.sizes();

    const auto height = input_shape[0];
    const auto width = input_shape[1];
    const auto channel = input_shape[2];
    if (channel == 1)
        return cuda_wls_single_forward(grad, order, winSize, height, width, channel);
    else
        return cuda_wls_forward(grad, order, winSize, height, width, channel);
}

at::Tensor spatiotemp(
    at::Tensor grad,
    at::Tensor curr_param,
    int order,
    int winSize,
    int iteration)
{
    CHECK_INPUT(grad);
    CHECK_INPUT(curr_param);

    torch::IntList input_shape = grad.sizes();

    const auto height = input_shape[0];
    const auto width = input_shape[1];
    const auto channel = input_shape[2];
    if (channel == 1)
        return cuda_spatiotemp_1D(grad, curr_param, order, winSize, height, width, channel, iteration);
    else
        return cuda_spatiotemp_3D(grad, curr_param, order, winSize, height, width, channel, iteration);
}

at::Tensor inv_var_weighted_ls(at::Tensor grad, at::Tensor variance, int order, int winSize)
{
    CHECK_INPUT(grad);
    CHECK_INPUT(variance);

    torch::IntList input_shape = grad.sizes();

    const auto height = input_shape[0];
    const auto width = input_shape[1];
    const auto channel = input_shape[2];

    if (channel == 1)
        return cuda_single_inv_var_wls(grad, variance, order, winSize, height, width, channel);
    else
        return cuda_inv_var_wls(grad, variance, order, winSize, height, width, channel);
}

std::vector<at::Tensor> rls_forward(at::Tensor grad, at::Tensor beta, at::Tensor P, int winSize, int order)
{
    CHECK_INPUT(grad);
    CHECK_INPUT(beta);

    torch::IntList input_shape = grad.sizes();

    const auto height = input_shape[0];
    const auto width = input_shape[1];
    const auto channel = input_shape[2];

    // if (channel == 1)
    //     return cuda_single_inv_var_wls(grad, variance, order, winSize, height, width, channel);
    // else
    //     return cuda_inv_var_wls(grad, variance, order, winSize, height, width, channel);

    if (channel == 1)
        return cuda_single_rls_forward(grad, beta, P, winSize, height, width, channel, order);
    else
        return cuda_rls_forward(grad, beta, P, winSize, height, width, channel, order);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("least_squares_forward", &least_squares_forward);
    m.def("spatiotemp", &spatiotemp);
    m.def("inv_var_weighted_ls", &inv_var_weighted_ls);
    m.def("rls_forward", &rls_forward);
}