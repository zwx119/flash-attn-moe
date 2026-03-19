import argparse
import math
import time
import torch


def estimate_smem_bytes_per_block(d: int, h: int, fa_warps: int, moe_warps: int, dtype_bytes: int = 4):
    # Rough SRAM model for overlap scheduling:
    # - FA side: one token tile for q/k/v (3 * D)
    # - MoE side: one token vector (D) + one hidden tile (H)
    # Add small constant overhead for staging/synchronization.
    fa_tile = 3 * d * dtype_bytes
    moe_tile = (d + h) * dtype_bytes
    overhead = 2048
    return fa_tile + moe_tile + overhead


def estimate_blocks_per_sm(
    d: int,
    h: int,
    fa_warps: int,
    moe_warps: int,
    regs_per_thread_est: int,
    reg_limit_per_sm: int,
    smem_limit_per_sm: int,
    max_threads_per_sm: int,
):
    threads = (fa_warps + moe_warps) * 32
    regs_per_block = threads * regs_per_thread_est
    by_regs = max(1, reg_limit_per_sm // max(1, regs_per_block))

    smem_bytes = estimate_smem_bytes_per_block(d, h, fa_warps, moe_warps)
    by_smem = max(1, smem_limit_per_sm // max(1, smem_bytes))

    by_threads = max(1, max_threads_per_sm // threads)
    blocks_per_sm = max(1, min(by_regs, by_smem, by_threads))
    return blocks_per_sm, {
        "threads_per_block": threads,
        "regs_per_block": regs_per_block,
        "smem_bytes_per_block": smem_bytes,
        "by_regs": by_regs,
        "by_smem": by_smem,
        "by_threads": by_threads,
    }


def choose_b_s(
    d: int,
    h: int,
    fa_warps: int,
    moe_warps: int,
    regs_per_thread_est: int,
    reg_limit_per_sm: int,
    smem_limit_per_sm: int,
    max_threads_per_sm: int,
):
    blocks_per_sm, occ_diag = estimate_blocks_per_sm(
        d,
        h,
        fa_warps,
        moe_warps,
        regs_per_thread_est,
        reg_limit_per_sm,
        smem_limit_per_sm,
        max_threads_per_sm,
    )
    token_budget = blocks_per_sm * max(fa_warps, moe_warps)

    candidates_b = [1, 2, 4]
    candidates_s = [8, 16, 24, 32, 48, 64]

    feasible = []
    fallback = []
    for b in candidates_b:
        for s in candidates_s:
            tokens = b * s
            if tokens <= token_budget:
                # maximize tokens first, then prefer larger S and B
                feasible.append((tokens, s, b))
            else:
                # fallback: nearest over-budget point if no feasible candidate exists
                fallback.append((tokens - token_budget, tokens, s, b))

    selection_note = ""
    if feasible:
        tokens, s, b = max(feasible, key=lambda x: (x[0], x[1], x[2]))
        selection_note = "max_under_budget"
    elif fallback:
        _, tokens, s, b = min(fallback, key=lambda x: (x[0], -x[1], -x[2], -x[3]))
        selection_note = "fallback_over_budget"
    else:
        # should never happen with current candidate lists
        b, s, tokens = 1, 8, 8
        selection_note = "default"

    return b, s, blocks_per_sm, occ_diag, token_budget, tokens, selection_note


def benchmark(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    t1 = time.time()
    return (t1 - t0) * 1000.0 / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--d", type=int, default=64)
    parser.add_argument("--h", type=int, default=32)
    parser.add_argument("--e", type=int, default=4)
    parser.add_argument("--fa-warps", type=int, default=2)
    parser.add_argument("--moe-warps", type=int, default=2)
    parser.add_argument("--regs-per-thread", type=int, default=64,
                        help="Estimated registers per thread from ncu/ptxas.")
    parser.add_argument("--reg-limit-per-sm", type=int, default=65536,
                        help="Register file size per SM in units of 32-bit registers.")
    parser.add_argument("--smem-limit-per-sm", type=int, default=102400,
                        help="Usable shared memory bytes per SM.")
    parser.add_argument("--max-threads-per-sm", type=int, default=2048,
                        help="Max resident threads per SM.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available in current runtime; code is generated but benchmark cannot run.")
        return

    import fa_moe_megakernel

    b, s, blocks_per_sm, occ_diag, token_budget, chosen_tokens, selection_note = choose_b_s(
        args.d,
        args.h,
        args.fa_warps,
        args.moe_warps,
        args.regs_per_thread,
        args.reg_limit_per_sm,
        args.smem_limit_per_sm,
        args.max_threads_per_sm,
    )
    device = "cuda"

    q = torch.randn(b, s, args.d, device=device, dtype=torch.float32)
    k = torch.randn(b, s, args.d, device=device, dtype=torch.float32)
    v = torch.randn(b, s, args.d, device=device, dtype=torch.float32)

    moe_in = torch.randn(b, s, args.d, device=device, dtype=torch.float32)
    w1 = torch.randn(args.e, args.d, args.h, device=device, dtype=torch.float32) * 0.02
    w2 = torch.randn(args.e, args.h, args.d, device=device, dtype=torch.float32) * 0.02
    route = torch.randint(0, args.e, (b * s,), device=device, dtype=torch.int64)

    def run_overlap():
        return fa_moe_megakernel.forward(q, k, v, moe_in, w1, w2, route, args.fa_warps, args.moe_warps)

    ms = benchmark(run_overlap)
    o_attn, o_moe = run_overlap()

    print("=== FA+MoE Megakernel Demo ===")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Chosen B={b}, S={s}, D={args.d}, H={args.h}, E={args.e}")
    print(f"Warps: FA={args.fa_warps}, MoE={args.moe_warps}, blocks_per_sm_est={blocks_per_sm}")
    print(
        f"Token budget (same-SM overlap model)={token_budget}, "
        f"chosen_tokens=B*S={chosen_tokens}, policy={selection_note}"
    )
    print(
        "Occupancy model: "
        f"threads/block={occ_diag['threads_per_block']}, "
        f"regs/block={occ_diag['regs_per_block']}, "
        f"smem/block={occ_diag['smem_bytes_per_block']}B, "
        f"limits(by_regs={occ_diag['by_regs']}, by_smem={occ_diag['by_smem']}, by_threads={occ_diag['by_threads']})"
    )
    print(f"Output shapes: attn={tuple(o_attn.shape)}, moe={tuple(o_moe.shape)}")
    print(f"Latency: {ms:.4f} ms/iter")


if __name__ == "__main__":
    main()
