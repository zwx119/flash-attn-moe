#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

#define WARP_SIZE 32

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__global__ void fa_moe_megakernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ moe_in,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const int64_t* __restrict__ route,
    float* __restrict__ o_attn,
    float* __restrict__ o_moe,
    int B,
    int S,
    int D,
    int E,
    int H,
    int fa_warps,
    int moe_warps
) {
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    const int num_tokens = B * S;

    if (warp_id < fa_warps) {
        const int token = blockIdx.x * fa_warps + warp_id;
        if (token >= num_tokens) return;

        const int b = token / S;
        const int s = token % S;

        for (int d = lane; d < D; d += WARP_SIZE) {
            float score = 0.f;
            for (int i = 0; i < D; ++i) {
                float qv = q[(b * S + s) * D + i];
                float kv = k[(b * S + s) * D + i];
                score += qv * kv;
            }
            float w = sigmoidf_fast(score * 0.01f);
            float vv = v[(b * S + s) * D + d];
            o_attn[(b * S + s) * D + d] = w * vv;
        }
    } else if (warp_id < fa_warps + moe_warps) {
        const int local = warp_id - fa_warps;
        const int token = blockIdx.x * moe_warps + local;
        if (token >= num_tokens) return;

        const int b = token / S;
        const int s = token % S;
        const int e = static_cast<int>(route[token]);

        const float* x = moe_in + (b * S + s) * D;
        const float* w1e = w1 + e * (D * H);
        const float* w2e = w2 + e * (H * D);

        for (int d = lane; d < D; d += WARP_SIZE) {
            float acc = 0.f;
            for (int h = 0; h < H; ++h) {
                float hidden = 0.f;
                for (int i = 0; i < D; ++i) {
                    hidden += x[i] * w1e[i * H + h];
                }
                hidden = hidden > 0.f ? hidden : 0.f;
                acc += hidden * w2e[h * D + d];
            }
            o_moe[(b * S + s) * D + d] = acc;
        }
    }
}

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
) {
    TORCH_CHECK(q.dtype() == torch::kFloat32, "q must be float32");
    TORCH_CHECK(k.dtype() == torch::kFloat32, "k must be float32");
    TORCH_CHECK(v.dtype() == torch::kFloat32, "v must be float32");
    TORCH_CHECK(moe_in.dtype() == torch::kFloat32, "moe_in must be float32");
    TORCH_CHECK(w1.dtype() == torch::kFloat32, "w1 must be float32");
    TORCH_CHECK(w2.dtype() == torch::kFloat32, "w2 must be float32");
    TORCH_CHECK(route.dtype() == torch::kInt64, "route must be int64");

    const int B = q.size(0);
    const int S = q.size(1);
    const int D = q.size(2);

    TORCH_CHECK(k.size(0) == B && k.size(1) == S && k.size(2) == D, "k shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == S && v.size(2) == D, "v shape mismatch");
    TORCH_CHECK(moe_in.size(0) == B && moe_in.size(1) == S && moe_in.size(2) == D, "moe_in shape mismatch");

    const int E = w1.size(0);
    const int H = w1.size(2);
    TORCH_CHECK(w1.size(1) == D, "w1 shape mismatch");
    TORCH_CHECK(w2.size(0) == E && w2.size(1) == H && w2.size(2) == D, "w2 shape mismatch");

    TORCH_CHECK(route.numel() == B * S, "route length mismatch");
    TORCH_CHECK(fa_warps > 0 && moe_warps > 0, "warps must be > 0");
    TORCH_CHECK(fa_warps + moe_warps <= 32, "total warps too large for one block");

    auto o_attn = torch::zeros_like(q);
    auto o_moe = torch::zeros_like(q);

    const int num_tokens = B * S;
    const int blocks = (num_tokens + max(fa_warps, moe_warps) - 1) / max(fa_warps, moe_warps);
    const int threads = (fa_warps + moe_warps) * WARP_SIZE;

    auto stream = at::cuda::getDefaultCUDAStream();
    fa_moe_megakernel<<<blocks, threads, 0, stream>>>(
        q.data_ptr<float>(),
        k.data_ptr<float>(),
        v.data_ptr<float>(),
        moe_in.data_ptr<float>(),
        w1.data_ptr<float>(),
        w2.data_ptr<float>(),
        route.data_ptr<int64_t>(),
        o_attn.data_ptr<float>(),
        o_moe.data_ptr<float>(),
        B,
        S,
        D,
        E,
        H,
        fa_warps,
        moe_warps
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {o_attn, o_moe};
}
