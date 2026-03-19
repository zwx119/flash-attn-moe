# flash-attn-moe: Simple FA + MoE Megakernel Overlap Demo

This folder contains a minimal CUDA extension that fuses a simplified FlashAttention-like path and a simplified MoE path in **one kernel launch**, using separate warp groups inside the same thread block.

## What this demo does

- Uses small-batch / small-seq settings (`B`, `S`) selected automatically.
- Splits work inside one CUDA block:
  - first warp group computes FA-like token transform,
  - second warp group computes token-wise routed MoE MLP.
- Runs both parts in one megakernel to overlap execution windows.

## Files

- `setup.py`: build CUDA extension via `torch.utils.cpp_extension`
- `src/bindings.cpp`: PyTorch binding
- `src/fa_moe_megakernel.cu`: megakernel implementation
- `run_demo.py`: chooses `B,S` and runs benchmark
- `requirements.txt`: minimal dependency

## Build

```bash
cd /mlx_devbox/users/zhaowenxuan.119/playground/flash-attn-moe
python3 setup.py build_ext --inplace
```

## Run

```bash
python3 run_demo.py
```

Optional args:

```bash
python3 run_demo.py --d 64 --h 32 --e 4 --fa-warps 2 --moe-warps 2
```

## Notes

- This is a prototype for overlap behavior, not numerically equivalent to production FlashAttention or expert kernels.
- If `torch.cuda.is_available()` is false in your current runtime, the benchmark cannot execute until you run in a CUDA-enabled environment.
