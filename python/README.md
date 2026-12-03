# Mostra (Python)

**Make your Python code run faster across every CPU core (and GPU) — by connecting steps with `|` and `&`.**

- **`a | b`** — run `a`, then pass the result to `b`.
- **`a & b`** — run `a` and `b` at the same time on the same input, and get both answers back together.
- **`group(a & b)`** — keep a pair grouped together instead of flattened.

Powered by a fast compiled Mojo engine that works out of the box on **both standard Python (`3.13+`) and free-threaded Python (`3.13t`, `3.14t`, `3.15t`)**.

---

## Why Use Mostra in Python?

- **~100× faster math on large arrays**: Process 1,000,000 numbers in ~1.6 ms instead of ~160 ms using fused multi-core Mojo stages.
- **~2.5×–3× faster normal Python tasks**: On free-threaded Python (`3.13t–3.15t`), plain Python functions connected with `&` run across CPU cores simultaneously.
- **Zero-copy interoperability**: Pass `array.array`, `memoryview`, NumPy, PyArrow, Polars, PyTorch, or JAX arrays directly without copying data.
- **Drop-in `@mojo_task`**: Compile and cache small Mojo functions directly inside your Python scripts for full native speed.
- **Built-in resilience & observability**: Retries, timeouts, fallbacks, bounded-memory streaming, timing reports, and automatic Mermaid/DOT diagrams.

---

## Installation

Prebuilt dual-ABI wheels are published on [PyPI](https://pypi.org/project/mostra/) for **macOS ARM64**, **Linux x86_64**, and **Linux aarch64**. Because Mostra currently pins Modular's nightly compiler (`mojo-compiler==1.3.0.dev2026120205`, and `max-core==26.8.0.dev2026120205` for GPU), point `pip` or `uv` at Modular's nightly wheel index (no `--pre` flag needed):

```bash
# Default (fast multi-core CPU engine):
pip install mostra --extra-index-url https://whl.modular.com/nightly/simple/

# Optional: add GPU acceleration (Metal / CUDA / ROCm via MAX):
pip install "mostra[max]" --extra-index-url https://whl.modular.com/nightly/simple/

# Or with uv (persists the Modular index into pyproject.toml):
uv add --index https://whl.modular.com/nightly/simple/ mostra
uv add --index https://whl.modular.com/nightly/simple/ "mostra[max]"
```

**Notes:**
- Works on both standard Python (`3.13+`) and **free-threaded Python (`3.13t`, `3.14t`, `3.15t`)** (including `mostra[max]`).
- Prebuilt PyPI wheels remain MAX-free; when `mostra[max]` is installed, Mostra automatically compiles and caches a dual-ABI GPU plugin under `~/.cache/mostra/gpu/` (or `$MOSTRA_CACHE_DIR/gpu/`) on first `has_gpu()`, `runtime_info()`, or `gpu_arrow_*` call.
- Verify your install with `python -c "import mostra; print(mostra.runtime_info())"`.

---

## Quick Examples

### 1. Run Steps Sequentially (`|`) and in Parallel (`&`)

```python
from mostra import spread, task

@task
def parse_int(text: str) -> int:
    return int(text)

@task
def double(x: int) -> int:
    return x * 2

@task
def add_ten(x: int) -> int:
    return x + 10

@spread
def merge(a: int, b: int) -> str:
    return f"double={a}, plus_ten={b}"

pipeline = parse_int | (double & add_ten) | merge
print(pipeline("5"))  # "double=10, plus_ten=15"
```

**Real gain:** Clean, reusable workflows where parallel branches run at the same time across CPU cores automatically (with real multi-core speedup for normal Python code on `3.13t+`).

---

### 2. Speed Up Array Math ~100× (CPU or GPU)

```python
from mostra import ArrowArray, native_arrow_float_linear, native_arrow_float_poly

col = ArrowArray([1.0, 2.0, 3.0, 4.0])
fast_pipe = native_arrow_float_linear(2.0, 1.0) | native_arrow_float_poly(1.0, 2.0, 3.0)
out = fast_pipe(col)
print(out.to_list())  # [34.0, 86.0, 162.0, 262.0]
```

**Real gain:** Chained steps fuse into one multi-core pass over your data (~100× faster than Python loops on 1M numbers), and accept NumPy, `memoryview`, `array.array`, PyArrow, Polars, PyTorch, or JAX arrays without copying your data. Replace `native_arrow_*` with `gpu_arrow_*` to run fused on your GPU.

---

### 3. Write Custom Native Steps Right Inside Python (`@mojo_task`)

```python
from mostra import mojo_task

@mojo_task(kind="int64")
def triple_plus_two():
    """
    def triple_plus_two(x: Int64) -> Int64:
        return x * 3 + 2
    """

print(triple_plus_two.map([1, 2, 3, 4], max_in_flight=4))  # [5, 8, 11, 14]
```

**Real gain:** Compiled and cached automatically — runs completely free of the Python GIL across all CPU cores even on standard Python.

---

### 4. Stream Large Workloads, Mix `async def`, & Add Fault Tolerance

```python
import asyncio
from mostra import TracingExecutor, async_task, fallback, retry, timeout

@async_task
async def fetch_a(x: int) -> int:
    await asyncio.sleep(0.01)
    return x + 1

@async_task
async def fetch_b(x: int) -> int:
    await asyncio.sleep(0.01)
    return x * 2

pipe = fetch_a & fetch_b
print(asyncio.run(pipe.arun(5)))  # (6, 10)

# Safe retries + deadline + backup:
safe = fallback(retry(timeout(pipeline, seconds=1.0), max_attempts=3), lambda _s: "fallback")

# Stream lazily with bounded memory:
for item in safe.stream(["1", "2", "3", "4"], max_in_flight=4, ordered=False):
    print(item)

# Inspect structure and timings:
print(pipeline.to_mermaid())
tracer = TracingExecutor(sequential=False)
_ = tracer.run(pipeline, "5")
print(tracer.format_report())
```

---

## Technical Guides & Architecture

- [Root Quickstart (`README.md`)](../README.md)
- [Python Hybrid, JIT, Zero-Copy & Streaming Guide](../docs/python-hybrid-async-streaming.md)
- [Combinators & Resilience Guide](../docs/combinators-and-resilience.md)
- [Executors & Introspection Guide](../docs/executors-and-introspection.md)
- [Mojo Pipelines Guide](../docs/mojo-pipelines.md)
- [Design & Architecture (`DESIGN.md`)](../DESIGN.md)

---

## License & Notices

Mostra is licensed under the Apache License 2.0 — see [LICENSE](../LICENSE) and [NOTICE](../NOTICE) for full third-party credits and citations.

Optional GPU acceleration (`mostra[max]`) uses Modular's **MAX SDK**, portions of which are governed by the [MAX License](https://www.modular.com/legal/max-license) (with open-source Mojo and MAX components under the Apache License 2.0 with LLVM Exceptions). Mostra is an independent project and is not affiliated with or endorsed by Modular Inc. or Qualcomm.
