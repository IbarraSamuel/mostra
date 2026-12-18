# Mostra Design & Architecture

This document describes the internal architecture, type-system encoding, execution model, memory and error-handling invariants, and CPython/C-ABI interoperability of **Mostra v2**.

For practical usage instructions and tutorials, see [README.md](README.md) and the topic guides under [`docs/`](docs/).

---

## Table of Contents

1. [Design Goals & Unified Operator Algebra](#1-design-goals--unified-operator-algebra)
2. [Repository & Module Layout](#2-repository--module-layout)
3. [Mojo Pipeline Engines & Memory Model](#3-mojo-pipeline-engines--memory-model)
4. [Pluggable Executors & Zero-Cost Tracing](#4-pluggable-executors--zero-cost-tracing)
5. [Python Extension (`mojo_mostra.so`) & Hybrid Execution](#5-python-extension-mojo_mostraso--hybrid-execution)
6. [`mostra.native_stage.v1` PyCapsule C-ABI Specification](#6-mostranative_stagev1-pycapsule-c-abi-specification)
7. [`asyncio` Integration & Sliding-Window Backpressure](#7-asyncio-integration--sliding-window-backpressure)
8. [Performance & Hybrid Parallelism Benchmarks](#8-performance--hybrid-parallelism-benchmarks)

---

## 1. Design Goals & Unified Operator Algebra

Mostra v2 unifies every Mojo and Python execution engine behind three composition primitives:

- **`a | b` (Sequential Pipe)**: Kleisli-like composition where `a.O == b.I` is verified statically (at compile time in Mojo, via PEP 695/646 generics in Python type checkers).
- **`a & b` (Associative Parallel Fan-Out)**: Broadcasts the shared input `I` to all branches inside **one flat `Executor.fork_join`** (`WorkStealingExecutor` by default) and collects outputs into a single flat tuple `(O1, O2, ..., On)`.
  - Associativity holds across left, right, and balanced trees: `((a & b) & c)`, `(a & (b & c))`, and `(a & b) & (c & d)` all collapse into a single `Parallel` node with one `fork_join` rather than spawning nested barriers.
- **`group(stage)` (Explicit Nesting Boundary)**: Wraps any stage in an opaque wrapper (`Group` / `OwnedGroup` / `RaisingGroup` / `AsyncGroup` in Mojo; `GroupedTask` in Python) whose `_IS_PARALLEL` marker is `False`, opting into nested tuple structure (`group(a & b) & group(c & d) -> ((O1, O2), (O3, O4))`) only when explicitly requested.

### How Associative Flattening Works in Mojo

Every stage trait (`Stage`, `FnTrait`, `AsyncFnTrait`, `FallibleStage`, `_MutCall`, `_AsyncMutCall`) defines `comptime _IS_PARALLEL: Bool = False`, overridden to `True` only on the flat variadic `Parallel` struct. Composition traits provide specialized `__and__` overloads:

1. `Stage & Stage -> Parallel[S1, S2]`
2. `Stage & Parallel[*R] -> Parallel[S1, *R]` (via `TypeList._Concat`)
3. `Parallel[*L] & Stage -> Parallel[*L, S2]`
4. `Parallel[*L] & Parallel[*R] -> Parallel[*L, *R]`

Because `Group[Inner]` conforms to `ComposableStage` with `_IS_PARALLEL = False`, wrapping `group(a & b)` routes through overload (1), preserving its `Tuple[O1, O2]` output as a single element in outer parallel fan-outs.

---

## 2. Repository & Module Layout

```text
mostra/
├── README.md                          # User-facing quickstart and usage guide
├── DESIGN.md                          # Architecture, runtime internals, C-ABI, benchmarks
├── docs/                              # Focused user guides
│   ├── mojo-pipelines.md
│   ├── combinators-and-resilience.md
│   ├── executors-and-introspection.md
│   └── python-hybrid-async-streaming.md
├── src/                               # Mojo package (`mostra`)
│   ├── _internal/
│   │   ├── os_sync.mojo               # Pure-Mojo POSIX/OS mutex, condvar, thread, TLS, CPU relax/yield, Linux futex parker
│   │   ├── work_stealing.mojo         # Chase-Lev _WorkStealingDeque, WorkStealingPool, fork_join, parallel_for, CancelToken
│   │   └── runtime.mojo               # Facade over std.runtime._asyncrt.TaskGroup, run_coro, uninitialized_storage, parallelism_level
│   ├── executors/
│   │   └── __init__.mojo              # Executor trait, WorkStealingExecutor (DefaultExecutor), Sequential/Bounded/Tracing/AsyncRTExecutor
│   ├── pipeline/                      # Value-passing & unit pipelines
│   │   ├── __init__.mojo              # Stage, ComposableStage, Fn, UnitFn, Sequence, Parallel, Group, Owned*, run_with, closures re-exports
│   │   ├── closures.mojo              # ClosureStage/stage & RaisingClosureStage/raising_stage for {imm} capturing closures
│   │   ├── compt.mojo                 # Zero-sized comptime F[fn], Unit[fn], Id, Spread[fn], metrics, to_mermaid/to_dot
│   │   ├── combinators.mojo           # Id, Select, variadic Spread, variadic Zip, range-split Map, OutputSink, stream_map, Branch
│   │   ├── span_par.mojo              # SimdKernel, FusedSimd, ParSpanStage (cache-tiled SIMD parallel_for & Span APIs)
│   │   ├── async_fn.mojo              # AF[fn], Sync[fn], AsyncSequence, AsyncParallel, AsyncGroup
│   │   ├── fallible.mojo              # FallibleStage, RaisingFn, RaisingSequence, RaisingParallel, raising_group, run_with
│   │   └── resilience.mojo            # Retry, Fallback, Timeout (cooperative TLS CancelToken), Recover
│   ├── stateful/                      # In-place `mut self` pipelines
│   │   ├── __init__.mojo              # MutStage, Series, flat Parallel (Executor.fork_join & run_with)
│   │   └── async_stage.mojo           # AsyncMutStage, AsyncSeries, flat AsyncParallel (1 TaskGroup)
│   └── interop/
│       ├── _py_abi.mojo               # Dual-ABI CPython shim (16B GIL vs 32B free-threaded 3.13t–3.15t PyObject/PyModuleDef, O(1) type cache)
│       ├── _py_capi.mojo              # CPython C-API symbol cache, PEP 703 free-threading detection/guards, shared native ABI types
│       ├── _py_buffer_dlpack.mojo     # PEP 3118 Py_buffer & DLPack v0.8/v1.0 zero-copy C-ABI helpers
│       ├── _py_arrow_simd.mojo        # Tile-fused SIMD & WorkStealingPool evaluators for Arrow/Buffer chains
│       ├── native_abi.mojo            # Public Mojo helpers for exporting mostra.native_stage.v1 PyCapsules
│       └── python_interop.mojo        # Core CPython extension (mojo_mostra.so): TaskGroup, NativeStage, ArrowBuffer, plan fusion (std-only)
├── extras/                            # Optional MAX-dependent Mojo modules (kept outside std-only src/)
│   ├── __init__.mojo
│   └── max_backend.mojo               # MaxDeviceExecutor backed by max.gpu.host.DeviceContext.CPU & max.algorithm.parallelize
├── hatch_build.py                     # Hatch build hook compiling python_cpu_interop.mojo (or python_gpu_interop.mojo when max is installed) and bundling _gpu_src for on-demand GPU plugins
├── python/                            # Python package (`mostra`)
│   └── src/
│       ├── interop/
│       │   ├── python_cpu_interop.mojo # Thin CPU-only entrypoint forwarding to mostra.interop.python_interop
│       │   ├── python_gpu_backend.mojo # Shared MAX GPU kernels, cached DeviceContext, pooled DeviceBuffers, and DeviceGraph cache
│       │   ├── python_gpu_interop.mojo # Optional MAX GPU entrypoint statically registering python_gpu_backend callbacks
│       │   └── python_gpu_plugin.mojo  # Standalone dual-ABI MAX GPU plugin exporting a mostra.gpu_backend.v1 PyCapsule
│       └── mostra/
│           ├── _gpu_plugin.py         # On-demand cached loader compiling & registering python_gpu_plugin.mojo when max-core is installed
│           ├── graph.py               # Combinable, Task, FnTask, GroupedTask, SerTaskGroup, ParTaskGroup
│           ├── combinators.py         # identity, select, spread, zip_tasks, map_task, branch, retry, fallback, timeout
│           ├── introspect.py          # GraphStats, to_mermaid, to_dot, SequentialExecutor, TracingExecutor
│           ├── native.py              # NativeTask, native_stage, native_*/gpu_* kernels, ArrowArray (Buffer/DLPack/Arrow), runtime_info
│           ├── jit.py                 # On-demand Mojo JIT compilation (compile_mojo_stage, @mojo_task)
│           ├── async_support.py       # AsyncTask, async_task, native asyncio arun
│           ├── streaming.py           # map_stage, stream_stage, astream_stage with sliding-window backpressure
│           └── mojo_mostra.pyi        # PEP 695/646 static type stubs for the native extension
├── examples/                          # Runnable Mojo & hybrid Python benchmark & backend benchmarks
└── tests/                             # Mojo test suites & `mojo doc` completeness verification
```

### Comparison of Mojo Pipeline Engines

| Module | Representation | Heap Alloc | Ownership | Error Model | Async | `Executor` Support |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| `mostra.pipeline` (borrowed) | `Pointer[S, origin]` | Zero | Immutable borrow (`ImmOrigin`) | Infallible | Sync | Yes |
| `mostra.pipeline` (`owned`) | By-value structs | Zero | Owned (`Movable`) | Infallible | Sync | Yes |
| `mostra.pipeline.compt` | Zero-sized types (ZST) | Zero | Stateless ZST | Infallible | Sync + `comptime` | Yes |
| `mostra.pipeline.async_fn` | Zero-sized types (ZST) | Zero | Stateless ZST | Infallible | `__async def` | Direct `TaskGroup` |
| `mostra.pipeline.fallible` | `Pointer[S, origin]` | Per-error msg | Immutable borrow (`ImmOrigin`) | `raises Error` | Sync | Yes (`run_with`) |
| `mostra.stateful` / `async_stage` | `_MutTaskRef` or owned | Zero | `MutOrigin` or owned | Infallible | Sync / `__async` | Sync: Yes / Async: `TaskGroup` |

---

## 3. Mojo Pipeline Engines & Memory Model

### Runtime Isolation (`src/_internal/`)

Mojo's coroutine scheduler (`std.runtime._asyncrt.TaskGroup` and `_run`) and MLIR placement initialization intrinsic (`__mlir_op.`lit.ownership.mark_initialized``) are confined to `src/_internal/runtime.mojo` (`TaskGroup`, `run_coro`, `uninitialized_storage[T]()`, `initialize_runtime`, `parallelism_level`). Pure-Mojo POSIX/OS synchronization (`OsMutex`, `OsCondVar`, `OsThread`, `OsTlsKey`, `OsParker`, `cpu_relax`, `os_yield`) lives in `src/_internal/os_sync.mojo`, and the lock-free Chase-Lev work-stealing runtime (`_WorkStealingDeque`, `WorkStealingPool`, `CancelToken` TLS propagation) lives in `src/_internal/work_stealing.mojo`.

### Work-Stealing `fork_join` & Help-First Scheduling

Whenever a flat `Parallel` / `Zip` / `RaisingParallel` / `stateful.Parallel` node with $N \ge 2$ branches executes via `WorkStealingExecutor` (`DefaultExecutor`):

1. Stack-allocated `StackTask` descriptors for branches $0 \dots N-2$ are pushed onto the current worker's local Chase-Lev deque (or the global injector if invoked from an external caller thread), waking idle workers.
2. Branch $N-1$ executes **inline on the calling thread**.
3. While `remaining.load[ordering=Ordering.acquire]() > 0`, the calling thread **helps first** by popping its local deque, stealing from peer deques, or draining the global injector before spinning with `cpu_relax()`, guaranteeing **deadlock-free arbitrary nesting** even when nested fan-out exceeds pool worker count. (`AsyncRTExecutor` retains inline-last `TaskGroup` scheduling for compatibility and coroutine pipelines.)

### Placement Initialization & Leak-Free Unwinding for Non-Trivial `Movable` Types

Output tuples (`Tuple[*Outputs]`) and `List[O]` buffers in `Parallel`, `OwnedParallel`, `Zip`, `Map`, `stream_map`, `ParSpanStage`, `compt.Parallel`, `AsyncParallel`, and `RaisingParallel` support arbitrary `Movable & Deinitable` types (such as `String` and `List[T]`), including types that are neither `Defaultable` nor `Copyable`:

- Output storage is allocated uninitialized via `uninitialized_storage[Tuple[...]]()` (or `List[O](unsafe_uninit_length=n)`).
- Each parallel branch writes its result directly into its disjoint output slot via `Pointer(to=slot).unsafe_write(val^)`. Because branch indices are strictly disjoint, concurrent writes require no locks.
- **Exception safety in `RaisingParallel`**: Each branch captures any raised error into a per-branch `Optional[String]` slot (on both sequential and parallel `run_with` paths). If one or more branches raise:
  - Every parallel branch runs to completion before `fork_join` returns.
  - Before re-raising (`Error` for a single failure, or `"Parallel stage failures (N): ..."` for multiple failures), `RaisingParallel` explicitly destroys (`unsafe_deinit_pointee()`) only those tuple slots whose branches succeeded and marks the partially initialized tuple destroyed (`lit.ownership.mark_destroyed`), preventing both double-frees on failed slots and memory leaks on succeeded slots.
- **Why `Stage` and `FallibleStage` remain distinct (`TODO(MOCO-4470)`)**: Mojo's typed `raises E` is currently unconditionally raising and cannot bind `E` to `Never` for zero-cost infallible callers (`MOCO-4470`). Keeping `Stage` (infallible) and `FallibleStage` (`raises`) separate preserves zero-overhead infallible pipelines today; once `MOCO-4470` lands, both traits can unify around a single `raises Self.ErrorType` abstraction.

### Compile-Time vs Runtime Parity (`mostra.pipeline.compt`)

Mojo's compile-time interpreter cannot invoke OS threading or pointer-pack FFI calls. `mostra.pipeline.compt` solves this by giving every `FnTrait` two execution entry points:

- `run_sequential(val)`: Purely synchronous evaluation used by `comptime_run[value]` and `SequentialExecutor` (with variadic `Spread` dispatching arities 1–8 via `_call_pack1`..`_call_pack8` inside `if __is_run_in_comptime_interpreter:` and arbitrary arity via `_create_dynamic_pack` at runtime).
- `run(val)` / `run_with(exec, val)`: Concurrent `DefaultExecutor` (`WorkStealingExecutor`) or custom `Executor` evaluation at runtime.

Because stages in `compt` are pure functions, `diamond.comptime_run[x]` evaluates arbitrarily nested parallel diamonds and `group(...)` hierarchies at compile time while `diamond.run(x)` dispatches the exact same type-level DAG concurrently at runtime.

### Non-Blocking Coroutine Composition (`mostra.pipeline.async_fn`)

`AsyncFnTrait` defines `@staticmethod __async def exec_async(in_ptr, out_ptr)` taking typed `Pointer`s rather than passing values across nested `run_coro` calls:

- Inner `AsyncParallel` and `AsyncSequence` nodes `cr_await` (`__await`) child coroutines directly on `TaskGroup` worker tasks instead of blocking OS worker threads inside nested synchronous `run_coro` barriers.
- Passing `in_ptr` and writing via `out_ptr.unsafe_write(...)` allows `Sync[fn]` and `AF[fn]` stages to accept and return non-trivial types (`Tuple`, `String`, `List`, custom structs) cleanly across suspension points.

### Adaptive Range Splitting in `Map`, `ParSpanStage`, and `stream_map`

- **`Map` (`map_stage`)**: Uses `Executor.parallel_for` with adaptive binary range-splitting down to `grain_size` on `WorkStealingPool` (or dynamic lock-free sub-range pulling without wave barriers when `BoundedExecutor` / `max_concurrency > 0` is used), preserving exact input order.
- **`ParSpanStage` (`mostra.pipeline.span_par`)**: Tiles contiguous `Span` / `MutSpan` buffers in cache-resident `tile_size` (`4096`) chunks across `Executor.parallel_for`, fusing `SimdKernel` pipelines (`FusedSimd`) in SIMD registers via `std.algorithm.vectorize`.
- **`stream_map`**: Processes an input `List[I]` in bounded windows of size `max_in_flight` via `Executor.parallel_for`, writing each window into reusable slot storage and draining completed items in exact input order into an `OutputSink` (`on_item(mut self, var item: O)`), keeping peak output memory at $O(\text{max\_in\_flight})$.

---

## 4. Pluggable Executors & Zero-Cost Tracing

`mostra.executors.Executor` exposes compile-time policy flags alongside `fork_join`, `parallel_for`, and tracing hooks:

```mojo
trait Executor:
    comptime IS_PARALLEL: Bool
    comptime IS_TRACING: Bool = False
    comptime IS_BOUNDED: Bool = False
    comptime SUPPORTS_CANCELLATION: Bool = False
    ...
```

- **Compile-Time Dead-Code Elimination**: `Parallel.run_with`, `Zip.run_with`, `RaisingParallel.run_with`, `stateful.Parallel.run_with`, and `compt.Parallel.run_with` branch on `comptime if E.IS_PARALLEL`, `comptime if E.IS_TRACING`, and `comptime if E.IS_BOUNDED`. When running under `WorkStealingExecutor` (`DefaultExecutor`, `IS_TRACING = False`, `IS_BOUNDED = False`), all timestamp calls (`perf_counter_ns()`) compile away completely.
- **Lock-Free Bounded Slot Pulling & Cancellation**: `BoundedExecutor` dispatches up to `min(max_workers, N)` workers pulling branch indices via a lock-free `Atomic[Int32].fetch_add(1)` with zero wave barriers. `Timeout` propagates a TLS `CancelToken` cooperatively into nested `Retry`, `Fallback`, `WorkStealingPool.parallel_for` (default `abort_on_cancel=True`), and worker threads (`WorkStealingExecutor` / `BoundedExecutor` propagate the TLS token with `abort_on_cancel=False` so infallible `Map` / `ParSpanStage` `List(unsafe_uninit_length=n)` outputs never leave uninitialized slots, while raising stages can poll `current_cancel_token()` to abort early).
- **Lock-Free Parallel Span Recording**: During parallel `fork_join`, `TracingExecutor` captures `(start_ns, end_ns)` timestamps into stack-allocated per-branch arrays inside worker trampolines and flushes them sequentially via `exec.record_span(name, start_ns, end_ns)` immediately after `fork_join` returns.
- **Optional MAX Backend (`extras/max_backend.mojo`)**: `MaxDeviceExecutor` integrates MAX's cached `DeviceContext.CPU` and `max.algorithm.parallelize` outside `src/` so the core `mostra` package stays `std`-only.
- **Python Executor Traversal**: Python's `SequentialExecutor` and `TracingExecutor` (`introspect.py`) recursively rewrite/instrument composite combinators (`MapTask`, `BranchTask`, `RetryTask`, `FallbackTask`, `TimeoutTask`, `ZipTask`, `GroupedTask`), guaranteeing that `SequentialExecutor` never spawns background threads even inside nested `map_task` or `zip_tasks` nodes.

---

## 5. Python Extension (`mojo_mostra.so`) & Hybrid Execution

`src/interop/python_interop.mojo` compiles into the CPython extension module `mostra.mojo_mostra`.

### Copy-on-Write Immutability & Precomputed Execution Plans

Python `TaskGroup` instances are **strictly immutable**. `with_task(target, mode)` and `TaskGroup.from_tasks(tasks, mode)` construct a new `TaskGroup` and eagerly compile its execution plan once at composition time:

- **Plan Classification**:
  - `_PLAN_ALL_NATIVE`: Every step/branch is a GIL-free `NativeStage` (or fused chain of `NativeStage`s).
  - `_PLAN_ALL_PYTHON`: Every step/branch is a Python callable or nested non-native `TaskGroup`.
  - `_PLAN_HYBRID`: Mixes GIL-free native chains and Python callables in the same graph.
- **Automatic Serial Chain Fusion**: In serial mode (`|`), contiguous `NativeStage`s are merged into a single `_ENTRY_NATIVE_CHAIN` backed by a contiguous array of register-passable `_NativeOp` descriptors (containing raw function pointers and scalar coefficients, with zero `PythonObject` or `String` references).
  - Consecutive stages validate/widen scalar tags in registers (`Int64 -> Float64` widens automatically; `Float64 -> Int64` raises `TypeError` cleanly).
  - A 4-stage serial native chain executes in **~0.16 µs/call** (1 Python unbox, 1 `GILReleased` scope, 4 register-level C-ABI/inline ops, 1 Python box).

### GIL Lifecycle in Parallel & Hybrid Graphs

When a parallel `TaskGroup` (`&`) executes:

1. **All-Native Fast Path (`_PLAN_ALL_NATIVE`)**:
   - Unboxes the Python input once on the caller thread while holding the GIL.
   - Enters `with GILReleased():` and dispatches all native branches (including fused multi-stage native chains) across Mojo's `WorkStealingPool` (stack-allocated output buffer up to `_STACK_PAR_LIMIT = 16` branches, heap-allocated above 16).
   - Re-acquires the GIL after `fork_join` completes and packs results directly into a CPython tuple via `PyTuple_New` / `PyTuple_SetItem`.
2. **Hybrid Path (`_PLAN_HYBRID`)**:
   - Unboxes inputs for all native branches up front on the caller thread, then enters `with GILReleased():` across Mojo `WorkStealingPool` workers.
   - Native branches run 100% GIL-free in parallel on worker threads (or without GIL release overhead on free-threaded PEP 703 Python `3.13t+` builds detected dynamically via `_Py_IsGILDisabled` / `PyUnstable_Module_SetGIL`); Python callable branches acquire `with GILAcquired():` only around their individual CPython call (`PyObject_CallOneArg` cached via `_py_capi.mojo`).
3. **PEP 654 Exception Aggregation**:
   - Per-branch CPython exceptions are captured via `PyErr_GetRaisedException()` without aborting sibling tasks prematurely.
   - After branch synchronization: if 1 branch failed, that exact exception (preserving original traceback) is restored via `PyErr_SetRaisedException`; if $>1$ branches failed, Mostra constructs and raises `ExceptionGroup` (or `BaseExceptionGroup` if any failure is a non-`Exception` `BaseException` such as `KeyboardInterrupt`).

### Dual-ABI Free-Threaded CPython Support (`_py_abi.mojo` & `_py_capi.mojo`)

Mojo's `std.python` module currently hardcodes CPython's standard 16-byte GIL `PyObject` header (`ob_type` at byte offset 8), whereas PEP 703 free-threaded builds (`3.13t`, `3.14t`, `3.15t`, compiled with `Py_GIL_DISABLED`) use a 32-byte `PyObject` header (`ob_tid`, `ob_flags`, `ob_mutex`, `ob_gc_bits`, `ob_ref_local`, `ob_ref_shared`, `ob_type` at offset 24). Loading a standard Mojo extension under `3.13t+` would corrupt `PyModuleDef` or re-enable the GIL.

`src/interop/_py_abi.mojo`, `src/interop/_py_capi.mojo`, `src/interop/python_interop.mojo`, and `python/src/mostra/jit.py` solve this with a **single dual-ABI `mojo_mostra.so`** that detects the host interpreter's ABI dynamically at load time:

1. **Runtime ABI Detection**: Probes the dynamic symbol `_Py_MergeZeroLocalRefcount` (exported exclusively by `Py_GIL_DISABLED` builds; `True` on `3.13t`/`3.14t`/`3.15t`, `False` on GIL `3.13`/`3.14`/`3.15`).
2. **Dual Object & Module Layouts**:
   - On standard GIL builds, delegates to `PythonModuleBuilder` / 16-byte `PyObject`.
   - On free-threaded builds, constructs 32-byte `_PyObjectFT` (`ob_flags = 4` / `_Py_STATICALLY_ALLOCATED_FLAG`, `ob_ref_local = 0xFFFFFFFF`), `_PyModuleDefFT`, and `_PyMojoObjectFT[T]` (placing the Mojo payload directly after the 32-byte header), registering module functions and heap types via `PyModule_Create2` and `PyType_FromSpec`.
3. **Zero-GIL Module Declaration**: Calls `PyUnstable_Module_SetGIL(mod, Py_MOD_GIL_NOT_USED)` on both `mojo_mostra.so` and every `@mojo_task` JIT-compiled module so importing Mostra or compiling Mojo stages never re-enables the GIL.
4. **O(1) Non-Raising Downcasts & Dynamic GIL Guards**: Registered type pointers (`TaskGroup`, `NativeStage`, `ArrowBuffer`) are cached in a fixed `Array[PyTypeObjectPtr, 4]` for lock-free O(1) pointer-equality downcasts (`_dual_try_downcast`), and `_py_capi.mojo` dynamically skips `PyEval_SaveThread` / `PyGILState_Ensure` overhead when `Py_GIL_DISABLED` is active.

### GIL-Free Batch Work-Stealing (`map_list`) & Arrow/DLPack/SIMD Zero-Copy

For any single `NativeStage` or any `TaskGroup` where `is_pure_native() == True`, `pipeline.map(...)` and `map_task(...)` bypass Python thread pools completely and invoke `map_list(items, max_concurrency)` in Mojo:

1. Unboxes the input sequence into a contiguous `NativeValue` buffer on the main thread.
2. Releases the GIL (`GILReleased`, or runs directly without GIL-release overhead on free-threaded `3.13t+`) and runs adaptive range-split work-stealing across `WorkStealingPool` (capped at `max_concurrency` when bounded).
3. Re-acquires the GIL and materializes the output Python `list`.

For columnar workloads:

- **PEP 3118 & DLPack Zero-Copy (`_py_buffer_dlpack.mojo`, `native.py`)**: `ArrowArray` / `ArrowBuffer` export and consume both PEP 3118 (`__buffer__` / `bf_getbuffer` / `bf_releasebuffer`) and DLPack v0.8/v1.0 (`__dlpack__` / `__dlpack_device__` PyCapsules) alongside Apache Arrow C Data Interface (`__arrow_c_array__`).
- **Tile-Fused Arrow SIMD (`_py_arrow_simd.mojo`)**: Contiguous `Float64`, `Float32`, and `Int64` chains evaluate in single-pass, cache-tiled (`_ARROW_TILE_SIZE = 4096`) `std.algorithm.vectorize` loops, dispatching across `WorkStealingPool` above `_ARROW_PAR_THRESHOLD = 16384` elements with zero intermediate buffer copies.
- **Cached GPU Execution (`python_gpu_backend.mojo`, `python_gpu_plugin.mojo`, `_gpu_plugin.py`)**: Uses a mutex-cached `DeviceContext`, pooled `DeviceBuffer`s (`create_sub_buffer(0, n)`), bulk host↔device DMA, single-kernel fused chains (`_run_gpu_arrow_float_chain`), device-resident DLPack fast paths, and CUDA/HIP `DeviceGraph` replay. Prebuilt CPU wheels auto-compile and cache `python_gpu_plugin.mojo` under `~/.cache/mostra/gpu/` (or `$MOSTRA_CACHE_DIR/gpu/`) when `mostra[max]` / `max-core` is installed, registering its C-ABI callbacks via a `mostra.gpu_backend.v1` `PyCapsule`.
- **On-Demand Mojo JIT (`python/src/mostra/jit.py`)**: `compile_mojo_stage` and `@mojo_task` compile inline Mojo scalar or Arrow kernels to cached dual-ABI (`Py_MOD_GIL_NOT_USED`) shared libraries exporting `"mostra.native_stage.v1"` PyCapsules.

---

## 6. `mostra.native_stage.v1` PyCapsule C-ABI Specification

External Mojo, C, C++, or Rust shared libraries can export GIL-free stages to Python Mostra without linking against `mojo_mostra.so` by returning a `PyCapsule` named `"mostra.native_stage.v1"` pointing to a heap-allocated `NativeStageDescriptor`.

### C-Compatible Data Layout

```c
// Capsule name: "mostra.native_stage.v1"

enum MostraNativeKind : int32_t {
    MOSTRA_NATIVE_KIND_INT64         = 0,
    MOSTRA_NATIVE_KIND_FLOAT64       = 1,
    MOSTRA_NATIVE_KIND_VALUE         = 2,
    MOSTRA_NATIVE_KIND_ARROW_FLOAT64 = 3,
    MOSTRA_NATIVE_KIND_ARROW_INT64   = 4,
};

enum MostraNativeValTag : int32_t {
    MOSTRA_NATIVE_VAL_INT64   = 0,
    MOSTRA_NATIVE_VAL_FLOAT64 = 1,
    MOSTRA_NATIVE_VAL_BOOL    = 2,
};

typedef struct MostraNativeValue {
    int32_t kind;       // MostraNativeValTag
    int32_t _pad;       // Explicit 8-byte alignment padding
    int64_t int_val;    // Used for INT64 and BOOL (0 or 1)
    double  float_val;  // Used for FLOAT64
} MostraNativeValue;    // 24 bytes

typedef int64_t (*MostraNativeIntFn)(int64_t x, void* ctx);
typedef double  (*MostraNativeFloatFn)(double x, void* ctx);
typedef int32_t (*MostraNativeValueFn)(
    const MostraNativeValue* input,
    MostraNativeValue* output,
    void* ctx
);
typedef int32_t (*MostraNativeArrowFloatFn)(
    const double* in_ptr,
    double* out_ptr,
    int64_t length,
    void* ctx
);
typedef int32_t (*MostraNativeArrowIntFn)(
    const int64_t* in_ptr,
    int64_t* out_ptr,
    int64_t length,
    void* ctx
);
typedef void (*MostraNativeCtxDeleter)(void* ctx);

typedef struct MostraNativeStageDescriptor {
    int32_t                kind;         // MostraNativeKind
    int32_t                _pad;         // Explicit 8-byte alignment padding
    void*                  fn_ptr;       // Function pointer matching `kind`
    void*                  ctx;          // Optional opaque user state (may be NULL)
    MostraNativeCtxDeleter ctx_deleter;  // Optional cleanup callback (may be NULL)
} MostraNativeStageDescriptor;
```

### ABI Contracts & Safety Invariants

- **GIL-Free Execution**: `fn_ptr` is invoked with the CPython GIL released, potentially concurrently from multiple Mojo worker threads. Implementations must be thread-safe and **must not** call CPython C-API functions without explicitly acquiring the GIL.
- **Status Codes (`NativeValueFn`)**: Returning `0` signals success; returning `_NATIVE_STATUS_OVERFLOW` (`-4`) raises Python `OverflowError`; any other non-zero status raises Python `RuntimeError`.
- **Strict Input Validation**: `bool` (`True`/`False`) is rejected with `TypeError` for `INT64` and `FLOAT64` stages (even though `bool` subclasses `int` in Python). Built-in integer linear kernels perform checked 64-bit arithmetic and raise `OverflowError` on signed 64-bit overflow.
- **Exception-Safe Capsule Destruction**: `mostra.interop.native_abi._destroy_descriptor_capsule` saves and restores any active CPython exception (`PyErr_GetRaisedException` / `PyErr_SetRaisedException`) around `ctx_deleter` and descriptor deallocation so garbage collection during stack unwinding never clobbers an in-flight exception.
- **Apache Arrow C Data Interface (`__arrow_c_array__`) & GPU Device-Resident Chain Fusion**:
  - `mojo_mostra.ArrowBuffer` and `mostra.ArrowArray` implement the official Apache Arrow PyCapsule protocol (`"arrow_schema"` and `"arrow_array"` pointing to C-ABI `ArrowCSchema` and `ArrowCArray`). Exported `ArrowCArray` descriptors hold a strong `Py_IncRef` on the owning `ArrowBuffer` in `private_data` and release it in the C-ABI `release` callback.
  - On input, `_unbox_for_arrow` downcasts `mostra.ArrowArray` / `mojo_mostra.ArrowBuffer` in $O(1)$ without capsule allocation, or consumes any external `__arrow_c_array__()` provider (`pyarrow.Array`, `polars.Series`, `nanoarrow`, etc.) directly from `ArrowCArray.buffers[1]` (rejecting `null_count > 0` with `ValueError`).
  - When consecutive GPU float stages (`gpu_arrow_float_linear`, `gpu_arrow_float_poly`) are chained via `|`, `_run_gpu_arrow_float_chain` fuses them onto a cached `max.gpu.host.DeviceContext` with pooled device buffers (sized via `create_sub_buffer`) and `DeviceGraph` replay on CUDA/HIP, copying host $\to$ device once at the start of the run and device $\to$ host once at the end.

---

## 7. `asyncio` Integration & Sliding-Window Backpressure

### Native `asyncio` Runner (`arun`)

`mostra.async_support.arun` walks the pipeline AST natively on the caller's `asyncio` event loop:

- `AsyncTask` coroutines are awaited directly on the event loop with zero thread-switching overhead.
- Synchronous tasks and `NativeTask`s run via `asyncio.to_thread(...)` so blocking or CPU-heavy stages never stall the event loop.
- **Subtree Batching**: Any `TaskGroup` subtree containing zero `AsyncTask` descendants (`_contains_async_stage(tg) == False`) is offloaded as a **single** `asyncio.to_thread(tg.call, msg)` call rather than decomposing per stage, preserving Mojo `WorkStealingPool` concurrency and native serial chain fusion.
- Calling an `@async_task` synchronously (`stage(x)`) when an event loop is already active on the current thread automatically delegates `asyncio.run(...)` to a dedicated daemon worker thread to avoid nested-loop `RuntimeError`s.

### Bounded Sliding-Window Streaming (`stream` / `astream`)

`mostra.streaming.stream_stage` and `astream_stage` maintain a strict sliding window of at most `max_in_flight` active items rather than wave barriers:

1. Initial prefill pulls at most `max_in_flight` items from the upstream iterator/generator.
2. Completed outputs are yielded **before** pulling the next upstream item, so an upstream iterator error never discards already-completed work and infinite generators never buffer unboundedly.
3. On early consumer `break` or mid-stream exception:
   - Upstream sync generators (`.close()`) and async generators (`.aclose()`) are closed immediately.
   - Sync thread pools unwind with `shutdown(wait=False, cancel_futures=True)` so slow in-flight threads do not block caller cleanup.
   - Async `astream` cancels and awaits all remaining in-flight `asyncio.Task`s so Python never emits `"Task exception was never retrieved"` warnings.
4. `TimeoutTask` in synchronous mode uses a lazily-initialized isolated daemon `ThreadPoolExecutor` rather than creating a fresh executor per call or sharing worker pools with `stream`/`map` (which could otherwise deadlock under nested timeouts).

---

## 8. Performance & Hybrid Parallelism Benchmarks

### Mojo Executor Backends (`examples/bench_backends.mojo`)

Measured on Apple M1 (8 CPUs, Mojo `1.3.0.dev2026120205`), comparing `WorkStealingExecutor` (`DefaultExecutor`) against `AsyncRTExecutor`:

| Benchmark | Mode | `WorkStealingExecutor` vs `AsyncRTExecutor` | Key Takeaway |
| :--- | :---: | :---: | :--- |
| Fine-grained & nested fan-outs (depth 1–4) | JIT (`pixi run bench_backends`) | **4.90× – 22.57× faster** | Help-first Chase-Lev `fork_join`; 0 deadlocks at depth 4 |
| Fine-grained & nested fan-outs (depth 1–4) | AOT (`-O3`) | **9.27× – 227.74× faster** | Stack-allocated `StackTask`, zero coroutine frame heap allocations |
| `BoundedExecutor(4)` straggler workload | JIT / AOT | Zero wave barriers | Lock-free `Atomic[Int32].fetch_add(1)` slot pulling |

### Python Hybrid, Columnar, Free-Threaded & GPU Benchmarks (`examples/benchmark_hybrid.py`)

Measured on Apple M1 (8 CPUs, Metal GPU) across free-threaded (`3.13t`, `3.14t`, `3.15t`, `gil_enabled=False`) and standard GIL (`3.15`) CPython builds:

| Workload | Python `3.15` (GIL) | Python `3.13t` (No-GIL) | Python `3.14t` (No-GIL) | Python `3.15t` (No-GIL) |
| :--- | :---: | :---: | :---: | :---: |
| `NativeStage` parallel 4-way (`&`) latency | **1.64 µs/call** | **1.58 µs/call** | **1.05 µs/call** | **1.55 µs/call** |
| `PyTask` parallel 4-way (`&`) latency | — | — | — | **75.69 µs/call** *(vs 190.56 µs baseline)* |
| Pure Python 4× CPU fan-out (`&`) | ~1.0× *(GIL-bound)* | **2.67×** (130.57 → 48.92 ms) | **2.40×** (128.27 → 53.34 ms) | **2.99×** (149.89 → 50.11 ms) |
| Batch `map(max_in_flight=4)` (GIL-free `map_list`) | **~3.7×** | — | — | **3.50×** (60.08 → 17.14 ms) |
| 1M `Float64` `ArrowArray` fused SIMD + MT | **79.25× – 91.99×** | — | **1.18 ms (131.88×)** | **1.62 ms (100.22×)** |
| 1M `Float64` `array.array('d')` zero-copy buffer | — | **0.87 ms (176.10×)** | — | **1.63 ms (99.67×)** |
| 1M `Float64` `memoryview` zero-copy buffer | — | — | — | **1.65 ms (98.53×)** |
| 1M `Float64` GPU single-kernel fused steady (Metal) | **17.97 ms** | — | — | Verified (`gpu_available=True`, `gil_enabled=False`) |

Reproduce on your hardware:

```bash
# Mojo backend benchmarks (WorkStealing vs AsyncRT vs Bounded)
pixi run bench_backends

# Python hybrid, Arrow/Buffer/DLPack SIMD, and GPU benchmarks
pixi run build_mojo_python
uv run python examples/benchmark_hybrid.py

# Free-threaded Python (e.g., 3.15t, 3.14t, or 3.13t)
python3.15t examples/benchmark_hybrid.py
```
