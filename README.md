# Mostra

**Make your Python and Mojo code run faster across every CPU core (and GPU) — with just two symbols.**

Most code runs one step at a time, leaving most of your computer sitting idle. **Mostra** lets you connect steps into a clean, readable flow that automatically runs work at the same time:

- **`a | b`** — **Then**: run `a`, and send its answer to `b`.
- **`a & b`** — **At the same time**: run `a` and `b` side by side on the same input, and get both answers back together.

That's the entire mental model. No messy thread code, no lock bugs, and no rewriting your app from scratch.

---

## Why Try Mostra?

Real speedups measured on an 8-core Apple Silicon laptop:

| What you want to do | Normal Python | With Mostra | Real gain |
| :--- | :---: | :---: | :--- |
| **Run math on 1,000,000 numbers** *(4 steps)* | ~160 ms | **~1.6 ms** | **~100× faster** |
| **Run 4 normal Python tasks at once** *(free-threaded Python 3.13t–3.15t)* | ~150 ms | **~50 ms** | **~3× faster** |
| **Process a batch of heavy jobs** | ~60 ms | **~17 ms** | **~3.5× faster** |
| **Launch parallel work in Mojo** | ~10–30 µs *(built-in async)* | **~0.1–1 µs** | **Up to 227× faster launch** |

Plus:
- **Keep your existing tools** — works directly with lists, `memoryview`, NumPy, PyArrow, Polars, PyTorch, and JAX without making extra copies of your data.
- **Drop in compiled Mojo speed from Python** — write a small fast function with `@mojo_task` and plug it straight into your Python pipeline.
- **Safe by default** — built-in retries, timeouts, fallbacks, memory-safe streaming for huge datasets, and automatic flowchart diagrams.

---

## Install in Seconds

### Python

Prebuilt dual-ABI wheels are published on [PyPI](https://pypi.org/project/mostra/) for **macOS ARM64**, **Linux x86_64**, and **Linux aarch64**, pinned to stable **Mojo `1.3.0`** (`mojo-compiler==1.3.0`, and `max-core==26.8.0` for GPU):

```bash
# Default install (fast multi-core CPU engine):
pip install mostra

# Optional: add GPU acceleration (Metal / CUDA / ROCm via MAX):
pip install "mostra[max]"

# Or with uv:
uv add mostra
uv add "mostra[max]"
```

**How it works:**
- Works on both standard Python (`3.13+`) and **free-threaded Python (`3.13t`, `3.14t`, `3.15t`)** out of the box (including `mostra[max]`).
- Prebuilt PyPI wheels stay lightweight and MAX-free; when `mostra[max]` is installed, Mostra automatically compiles and caches a dual-ABI GPU plugin for your host accelerator under `~/.cache/mostra/gpu/` (or `$MOSTRA_CACHE_DIR/gpu/`) on the first `has_gpu()`, `runtime_info()`, or `gpu_arrow_*` call. Subsequent runs load from cache automatically.
- Verify your install at any time with:

```bash
python -c "import mostra; print(mostra.runtime_info())"
```

### Mojo (`1.3.0`, via Pixi & Mojo Forge)

Prebuilt `.mojoc` packages are published on [Mojo Forge](https://prefix.dev/mojo-forge) for **macOS ARM64**, **Linux x86_64**, and **Linux aarch64**. Add the channel to your `pixi.toml`:

```toml
[workspace]
channels = ["https://prefix.dev/max", "https://prefix.dev/mojo-forge", "https://prefix.dev/conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]

[dependencies]
mojo = "==1.3.0"
mostra = ">=1.3.1,<1.4"
```

```bash
pixi install
pixi run mojo run main.mojo
```

---

## See It in Action (Python)

### 1. Run Steps Side by Side in 5 Lines

```python
from mostra import spread, task

@task
def parse_price(text: str) -> float:
    return float(text.strip("$"))

@task
def apply_discount(price: float) -> float:
    return price * 0.90

@task
def estimate_tax(price: float) -> float:
    return price * 0.08

@spread
def total_receipt(discounted: float, tax: float) -> str:
    return f"Total: ${discounted + tax:.2f}"

# Parse first, then calculate discount and tax AT THE SAME TIME, then combine:
checkout = parse_price | (apply_discount & estimate_tax) | total_receipt

print(checkout("$100"))  # "Total: $98.00"
```

**Real gain:** Your workflow reads like a diagram from left to right. On free-threaded Python (`3.13t+`), normal Python branches connected with `&` run on separate CPU cores at the same time — giving **2.4×–3× real speedups** with zero extra setup.

*(Want nested output groups instead of a flat tuple? Wrap any pair with `group(a & b)`.)*

---

### 2. Process 1,000,000 Numbers ~100× Faster

Need to transform a huge list of numbers? Built-in fast stages run compiled Mojo code across all your CPU cores automatically — and accept `ArrowArray`, `array.array`, `memoryview`, NumPy, PyArrow, or Polars directly:

```python
from mostra import ArrowArray, native_arrow_float_linear, native_arrow_float_poly

prices = ArrowArray([float(i) for i in range(1_000_000)])

# Chain multiple math steps — Mostra fuses them into a single high-speed pass:
adjust = native_arrow_float_linear(scale=1.5, bias=0.25)
curve  = native_arrow_float_poly(c0=1.0, c1=-0.5, c2=0.25)

fast_pipeline = adjust | curve
result = fast_pipeline(prices)  # ~1.6 ms instead of ~160 ms in plain Python!
```

**Real gain:** Instead of looping in Python one number at a time (~160 ms), Mostra combines your steps into a single pass that uses every CPU core and hardware vector math at once — **~100× faster**, with zero copies when sharing data with NumPy, Polars, PyArrow, or PyTorch.

> Have a GPU? Swap `native_arrow_*` for `gpu_arrow_float_linear` / `gpu_arrow_float_poly`. Chained GPU steps stay on the GPU from start to finish in one fused launch.

---

### 3. Write Your Own Ultra-Fast Step in Python (`@mojo_task`)

Don't see the exact math you need? Drop a small Mojo function right inside your Python file — Mostra compiles and caches it once, then runs it at full native speed alongside your normal Python tasks:

```python
from mostra import mojo_task

@mojo_task(kind="float64")
def fast_score():
    """
    def fast_score(x: Float64) -> Float64:
        return x * x + 2.0 * x + 1.0
    """

# Runs at full speed across all CPU cores — even on standard Python:
scores = fast_score.map([1.0, 2.0, 3.0, 4.0], max_in_flight=4)
print(scores)  # [4.0, 9.0, 16.0, 25.0]
```

**Real gain:** Accelerate only the slow 5% of your Python program without leaving Python or manually managing C/C++ extensions. Behind the scenes, `@mojo_task` compiles and caches a native Mojo stage that runs completely outside Python's GIL.

---

### 4. Stream Huge Datasets & Protect Flaky Steps

```python
from mostra import fallback, retry, task, timeout

@task
def fetch_price(sku: str) -> float:
    return 19.99

@task
def cached_price(_sku: str) -> float:
    return 20.00

# Automatically retry slow or flaky steps, with a deadline and backup:
safe_fetch = fallback(
    retry(timeout(fetch_price, seconds=1.0), max_attempts=3, backoff=0.05),
    cached_price,
)

# Stream thousands (or infinite!) items while keeping at most 4 active at once:
for sku_price in safe_fetch.stream((f"item-{i}" for i in range(10_000)), max_in_flight=4):
    print(sku_price)
    break  # stops early and cleans up pending work automatically
```

**Real gain:** Process massive datasets with flat, predictable memory usage, and keep workflows running smoothly when external services hiccup.

---

### 5. Mix `async def` & Visualize Your Pipeline Automatically

```python
import asyncio
from mostra import TracingExecutor, async_task

@async_task
async def fetch_profile(user_id: int) -> str:
    await asyncio.sleep(0.01)
    return f"user-{user_id}"

@async_task
async def fetch_points(user_id: int) -> int:
    await asyncio.sleep(0.01)
    return user_id * 10

dashboard = fetch_profile & fetch_points

print(asyncio.run(dashboard.arun(7)))  # ("user-7", 70)
print(dashboard.to_mermaid())          # generates a Mermaid flowchart automatically!

# See exactly where time is spent:
tracer = TracingExecutor(sequential=False)
_ = tracer.run(dashboard, 7)
print(tracer.format_report())
```

**Real gain:** Mix async web/database calls with CPU-heavy steps in one graph, measure every step's timing, and auto-generate up-to-date diagrams straight from code.

---

## See It in Action (Mojo)

The exact same `|` and `&` operators work natively in Mojo — with compile-time type checking, inline closures, and a built-in multi-core engine that launches parallel tasks in fractions of a microsecond:

```mojo
from mostra.pipeline import Fn, stage
from mostra.pipeline.combinators import spread

def parse_int(s: String) -> Int:
    try:
        return Int(s)
    except:
        return 0

def format_total(a: Int, b: Int) -> String:
    return String("Total: ", a + b)

def main():
    var bonus = 10
    def double_val(x: Int) {imm} -> Int: return x * 2
    def add_bonus(x: Int) {imm} -> Int: return x + bonus

    var parse = Fn(parse_int)
    var merge = spread(format_total)

    # Parse -> run both branches in parallel across CPU cores -> combine:
    var pipe = parse | (stage(double_val) & stage(add_bonus)) | merge
    print(pipe("15"))  # "Total: 55"
```

**Real gain:** Express complex parallel graphs in a few lines with zero boilerplate. Behind the scenes, Mostra runs your work on a lock-free work-stealing thread pool (stack-allocated tasks, deadlock-free nesting), making parallel dispatch **up to 227× faster** than Mojo's built-in coroutine tasks.

Want to process big arrays at maximum hardware speed in Mojo? Combine `SimdKernel` stages with `|` and run them with `par_span` — Mostra fuses every step into registers and splits tiles across all CPU cores automatically.

---

## Ready to Go Deeper?

All technical specifications, advanced APIs, and architecture details live in the focused guides:

| Guide | What's Inside |
| :--- | :--- |
| **[Python Hybrid, JIT, Zero-Copy & Streaming Guide](docs/python-hybrid-async-streaming.md)** | `@mojo_task` JIT caching, Buffer Protocol (`memoryview`/NumPy), DLPack (PyTorch/JAX/CuPy), Apache Arrow, custom C-ABI `PyCapsule` extensions, free-threaded `3.13t–3.15t`, `asyncio` (`arun`), and sliding-window streaming. |
| **[Mojo Pipelines Guide](docs/mojo-pipelines.md)** | Borrowed & `owned` pipelines, capturing closures (`stage` / `raising_stage`), `SimdKernel` + `ParSpanStage`, compile-time `compt` graphs (`comptime_run`), `__async`, fallible (`raises`), stateful (`mut self`), and GPU `DeviceBuffer` pipelines. |
| **[Combinators & Resilience Guide](docs/combinators-and-resilience.md)** | `identity`, `select`, variadic `spread` & `zip_*`, `map_stage` / `map_task`, `stream_map`, `branch`, `retry`, `fallback`, cooperative `CancelToken` `timeout`, and `recover`. |
| **[Executors & Introspection Guide](docs/executors-and-introspection.md)** | Pluggable `Executor` trait, `WorkStealingExecutor`, `BoundedExecutor`, `SequentialExecutor`, `TracingExecutor`, `AsyncRTExecutor`, optional `MaxDeviceExecutor`, custom executors, `GraphStats`, and Mermaid/DOT diagrams. |
| **[Design & Architecture (`DESIGN.md`)](DESIGN.md)** | Internal work-stealing runtime (`WorkStealingPool`), Chase-Lev deques, dual-ABI free-threaded CPython shim (`_py_abi.mojo`), tile-fused SIMD & GPU `DeviceGraph` internals, C-ABI spec, and full benchmark tables. |
| **[Changelog (`CHANGELOG.md`)](CHANGELOG.md)** | Release history and notable changes. |

---

## Running Tests & Benchmarks

```bash
# Clone and set up the development environment:
git clone https://github.com/IbarraSamuel/mostra.git
cd mostra
pixi install          # default (fast multi-core CPU, mojo-compiler==1.3.0)
pixi install -e max   # optional: with GPU support (max-core==26.8.0)

# Run all Mojo + Python tests and docstring checks:
pixi run tests

# Run the Mojo backend benchmark (WorkStealing vs AsyncRT vs Sequential):
pixi run bench_backends

# Run the Python hybrid, Arrow/Buffer SIMD, and free-threaded benchmarks:
uv run python examples/benchmark_hybrid.py

# Lint and type-check Python:
uv run --no-sync ruff check python/ hatch_build.py examples/
uv run --no-sync ty check
```

---

## License, Credits & Notices

- **Mostra** is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full details.
- **Modular (Mojo & optional MAX)**:
  - Mostra uses **Mojo** (`mojo-compiler`, Apache License 2.0 with LLVM Exceptions).
  - If you install the optional GPU/MAX extras (`mostra[max]` or `pixi -e max`), portions of Modular's **MAX SDK** and its binary distribution are governed by the [MAX License](https://www.modular.com/legal/max-license) (with open-source components under Apache License 2.0 with LLVM Exceptions). Mostra does not bundle MAX in its source repository or default CPU package; any redistribution that includes MAX remains subject to the MAX License.
  - Mostra is an independent project and is not affiliated with, endorsed by, or sponsored by Modular Inc. or Qualcomm. Mojo and MAX are trademarks of Modular Inc.
- **Credits & Standards**: Mostra's work-stealing runtime and zero-copy interop implement published algorithms and open standards from scratch, including the Chase-Lev work-stealing deque (Chase & Lev 2005; Lê et al. 2013), xorshift64\* (Marsaglia / Vigna), the Apache Arrow C Data Interface, DLPack, and CPython's Buffer Protocol / PEP 703 free-threaded ABI. Full citations and attributions are listed in [NOTICE](NOTICE).
