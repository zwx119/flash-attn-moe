#include <torch/extension.h>

std::vector<torch::Tensor> fa_moe_forward_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor moe_in,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor route,
    int fa_warps,
    int moe_warps
);

std::vector<torch::Tensor> fa_moe_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor moe_in,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor route,
    int fa_warps,
    int moe_warps
) {
    TORCH_CHECK(q.is_cuda(), "q must be CUDA tensor");
    TORCH_CHECK(k.is_cuda(), "k must be CUDA tensor");
    TORCH_CHECK(v.is_cuda(), "v must be CUDA tensor");
    TORCH_CHECK(moe_in.is_cuda(), "moe_in must be CUDA tensor");
    TORCH_CHECK(w1.is_cuda(), "w1 must be CUDA tensor");
    TORCH_CHECK(w2.is_cuda(), "w2 must be CUDA tensor");
    TORCH_CHECK(route.is_cuda(), "route must be CUDA tensor");
    return fa_moe_forward_cuda(q, k, v, moe_in, w1, w2, route, fa_warps, moe_warps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &fa_moe_forward, "FA+MoE overlap forward (CUDA)");
}
