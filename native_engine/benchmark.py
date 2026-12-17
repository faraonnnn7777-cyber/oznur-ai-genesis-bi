"""Native tensor matmul benchmark against NumPy reference."""
import time
import numpy as np
from .tensor import Tensor

def main():
    rng = np.random.default_rng(0)
    for n in (16, 32, 64):
        a, b = rng.normal(size=(n, n)), rng.normal(size=(n, n))
        ta, tb = Tensor(a.tolist()), Tensor(b.tolist())
        t = time.perf_counter(); out = ta @ tb; native = time.perf_counter() - t
        t = time.perf_counter(); ref = a @ b; numpy = time.perf_counter() - t
        err = np.max(np.abs(np.array(out.tolist()) - ref))
        print(f"{n}x{n}: native={native*1000:.2f} ms numpy={numpy*1000:.3f} ms max_err={err:.2e}")

if __name__ == "__main__":
    main()
