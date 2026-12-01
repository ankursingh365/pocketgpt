"""Check that PyTorch can see the GPU, and measure its speed."""
import time

import torch


def main() -> None:
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("No GPU found -> PyTorch is probably the CPU-only build. Re-run step 2.3.")
        return

    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    print(f"GPU             : {props.name}")
    print(f"VRAM            : {props.total_memory / 1024**3:.1f} GB")
    print(f"CUDA (PyTorch)  : {torch.version.cuda}")
    print(f"bf16 supported  : {torch.cuda.is_bf16_supported()}")

    # Mini benchmark: multiply two 4096 x 4096 matrices in bf16.
    n = 4096
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    for _ in range(3):          # warm-up: the first calls include one-time setup cost
        a @ b
    torch.cuda.synchronize()    # wait until the GPU has really finished

    iters = 20
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    flops = 2 * n**3 * iters    # one n x n matmul = n^3 multiplies + n^3 adds
    print(f"bf16 matmul     : {flops / elapsed / 1e12:.1f} TFLOPS")
    print(f"Peak VRAM used  : {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")


if __name__ == "__main__":
    main()