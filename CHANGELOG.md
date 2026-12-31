# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.3.3] - 2026-12-31

### Changed
- **Moved package sources from `src/` to `src/mostra/`**: Relocated `__init__.mojo`, `_internal/`, `executors/`, `interop/`, `pipeline/`, and `stateful/` under `src/mostra/` so `mostra` has a unique package directory/module root. This avoids a Mojo compiler/package collision when two `.mojoc` packages are precompiled from the same source folder name (`src/`) and define `enum`/`union`/struct types with the same names (e.g., `Mode`, `Result`, `Kind`, `KindTag`, `CaseStyle`, `OneOf`), allowing packages to be imported together safely.
- **Updated build, packaging, and GPU plugin metadata**: Configured `[tool.pixi.package.build.config.pkg]` (`path = "src/mostra"`, `format = "precompiled"`) with `pixi-build-mojo >=0.3.0,<1`, updated `pyproject.toml`, `conda.recipe/recipe.yaml`, `hatch_build.py`, `python/src/mostra/_gpu_plugin.py`, `python/src/interop/*.mojo`, `tests/test_docs_completeness.mojo`, and documentation references to `src/mostra/` and `-I src` / `mostra.*` imports.

## [1.3.0] - 2026-12-18

### Changed
- **Updated to stable Mojo `1.3.0` and MAX `26.8.0` with exact version pins**: Pinned `mojo-compiler==1.3.0`, `mojo==1.3.0`, and `max-core==26.8.0` across `pyproject.toml`, `uv.lock`, `pixi.lock`, and CI/release workflows; removed nightly index and `--prerelease=allow` requirements so `pip install mostra` and `pip install "mostra[max]"` resolve directly from PyPI and Pixi resolves from stable `https://prefix.dev/max`.
- **Mojo `1.3.0` stdlib compatibility**: Migrated removed `TypeList._concat` to `TypeList._Concat`, updated deprecated `TypeList` helpers (`Of`, `Map`, `Tabulate`), and added explicit `from std.memory import OpaquePointer` / `MutOpaquePointer` imports across `src/`, `extras/`, `python/src/interop/`, `examples/`, and `tests/` for warning-free compilation.
- **Documentation updates**: Updated `README.md`, `python/README.md`, `docs/python-hybrid-async-streaming.md` (Mojo `1.3.0` `Pointer` + `unsafe_offset=` in `@mojo_task(kind="arrow_float64")` and dynamic GPU plugin docs), `docs/executors-and-introspection.md`, `DESIGN.md`, and `NOTICE`.

## [0.2.1] - 2026-12-03

### Added
- **On-demand cached MAX GPU backend plugin (`python/src/mostra/_gpu_plugin.py`, `python/src/interop/python_gpu_plugin.mojo`)**: Prebuilt PyPI CPU wheels now automatically detect installed MAX Mojo libraries (`mostra[max]` / `max-core`), compile a dual-ABI GPU plugin once for the host accelerator (cached under `~/.cache/mostra/gpu/` or `$MOSTRA_CACHE_DIR/gpu/`), and register its C-ABI callbacks via a `mostra.gpu_backend.v1` PyCapsule while keeping PyPI wheels MAX-free and PEP 703 free-threaded (`3.13t`–`3.15t`) compatible.

### Changed
- **Pinned Modular nightly versions across `uv`, `pixi`, and CI/release workflows**: Pinned `mojo-compiler==1.3.0.dev2026120205`, `mojo==1.3.0.dev2026120205`, and switched the `max` extra and Pixi `max-gpu` feature to `max-core==26.8.0.dev2026120205` (`py3-none` wheels, eliminating dependency conflicts, removing the need for `--pre`, and enabling GPU support on free-threaded Python `3.13t`–`3.15t`).
- **Active-venv Mojo binary discovery for GPU plugin**: `_gpu_plugin.py` checks the active Python environment (`sys.executable` sibling / `modular/bin/mojo`) before falling back to `PATH`.
- **Installation docs (`README.md`, `python/README.md`)**: Updated installation instructions to PyPI `pip` / `uv` commands with Modular's nightly index and documented how `mostra[max]` GPU plugin caching works.

## [0.2.0] - 2026-12-03

### Added
- **Lock-free Chase-Lev work-stealing runtime (`src/_internal/work_stealing.mojo`, `src/_internal/os_sync.mojo`)**: Pure-Mojo POSIX/OS synchronization, stack-allocated help-first `fork_join` (deadlock-free under arbitrary nesting), adaptive range-split `parallel_for`, and thread-local cooperative `CancelToken`.
- **Pluggable zero-cost `Executor` architecture (`mostra.executors`, `extras.max_backend`)**: `WorkStealingExecutor` (new `DefaultExecutor`), `SequentialExecutor`, lock-free atomic slot-pulling `BoundedExecutor`, `TracingExecutor`, `AsyncRTExecutor`, and optional `MaxDeviceExecutor`.
- **Capturing Mojo closures (`mostra.pipeline.closures`)**: `stage(...)` / `ClosureStage` and `raising_stage(...)` / `RaisingClosureStage` for zero-heap-allocation `{imm}` capturing closures.
- **SIMD cache-tiled parallel span stages (`mostra.pipeline.span_par`)**: `SimdKernel`, register-fused `FusedSimd` (`|`), and `ParSpanStage` (`par_span`) executing `std.algorithm.vectorize` over contiguous `Span`/`MutSpan` buffers and `List` pipelines.
- **Zero-copy Python Buffer Protocol & DLPack (`ArrowArray`)**: PEP 3118 / PEP 688 (`__buffer__`, `ArrowArray.from_buffer`) and DLPack v0.8 / v1.0 (`__dlpack__`, `__dlpack_device__`, `ArrowArray.from_dlpack`) alongside Apache Arrow C Data Interface (`__arrow_c_array__`).
- **On-demand Mojo JIT (`@mojo_task`, `compile_mojo_stage`)**: Compiles inline Mojo functions or `.mojo` files (`int64`, `float64`, `arrow_float64`, `arrow_int64`) into disk-cached (`MOSTRA_CACHE_DIR`) dual-ABI (`Py_MOD_GIL_NOT_USED`) GIL-free stages.
- **Dual-ABI free-threaded Python `3.13t` / `3.14t` / `3.15t` support (`src/interop/_py_abi.mojo`)**: Single `mojo_mostra.so` dynamically adapts to 16-byte GIL `PyObject` and 32-byte free-threaded `_PyObjectFT` layouts, calling `PyUnstable_Module_SetGIL(..., Py_MOD_GIL_NOT_USED)` so importing Mostra or using `@mojo_task` never re-enables the GIL.
- **Backend benchmark suite (`examples/bench_backends.mojo`)**: `pixi run bench_backends` comparing `WorkStealingExecutor`, `AsyncRTExecutor`, `BoundedExecutor`, and `SequentialExecutor`.
- **Attribution & Licensing (`NOTICE`)**: Added Apache-2.0 `NOTICE` file covering Modular Mojo/MAX license disclosures and third-party algorithm/specification credits.

### Changed
- **Breaking (Mojo combinators)**: Replaced fixed-arity `Spread2..4` and `Zip2..3` with fully variadic `Spread` and `Zip` (`mostra.pipeline.combinators`, `mostra.pipeline.compt`).
- Migrated all Mojo sync pipeline engines (`pipeline`, `compt`, `combinators`, `fallible`, `resilience`, `stateful`) and `mojo_mostra.so` onto `WorkStealingExecutor` / `WorkStealingPool` by default.
- Emitted dual-ABI `py3-none-<platform>` wheels (`hatch_build.py`) tested in CI & Release across Python `3.13`, `3.13t`, `3.14`, `3.14t`, `3.15`, and `3.15t`.
- Expanded `runtime_info()` to report `gpu_available`, `backend`, and `pool_workers`.
- Rewrote `README.md` and `python/README.md` for approachable, benefit-driven onboarding while keeping detailed technical references in `docs/` and `DESIGN.md`.

### Performance
- **Mojo `WorkStealingExecutor` vs `AsyncRTExecutor`**: **4.90×–22.57× faster** (JIT) and **9.27×–227.74× faster** (AOT) on fine-grained and nested fan-outs with zero deadlocks at depth 4 and zero wave barriers on `BoundedExecutor`.
- **Tile-fused Arrow/Buffer SIMD (`_py_arrow_simd.mojo`)**: Single-pass L1 cache-tiled (`4096`) `vectorize` + `WorkStealingPool` evaluation achieving **79×–176×** speedups on 1M-element `Float64` chains with zero intermediate allocations.
- **Cached GPU execution (`python_gpu_interop.mojo`)**: Mutex-cached `DeviceContext`, pooled `DeviceBuffer`s (`create_sub_buffer`), single-kernel fused float chains, bulk DMA, device-resident DLPack fast paths, and CUDA/HIP `DeviceGraph` replay.
- **Free-threaded Python (`3.13t`–`3.15t`)**: Verified **2.40×–2.99×** scaling on pure-Python 4-way `&` fan-outs and **1.05–1.58 µs/call** 4-way native parallel dispatch with `gil_enabled=False`.

## [0.1.0] - 2026-12-02

### Added
- Series/Parallel pipeline runner on top of Mojo `asyncrt` with compile-time and runtime combinators, fallible stages, resilience (retry, timeout, fallback), stateful/async stages, executors, and introspection.
- GIL-free native Mojo C-ABI v1 stages (`TaskGroup`, `map_list`, `native_stage`, fused chains) and Python hybrid async/bounded streaming support.
- Arrow C Data Interface columnar support and optional MAX GPU stage execution.
- Portable Hatchling wheel build hook (`mojo_mostra.so`) and GitHub Actions CI/CD workflows for PyPI Trusted Publishing and GitHub Releases.

[Unreleased]: https://github.com/IbarraSamuel/mostra/compare/v1.3.3...HEAD
[1.3.3]: https://github.com/IbarraSamuel/mostra/compare/v1.3.2...v1.3.3
[1.3.0]: https://github.com/IbarraSamuel/mostra/compare/v0.2.1...v1.3.0
[0.2.1]: https://github.com/IbarraSamuel/mostra/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/IbarraSamuel/mostra/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/IbarraSamuel/mostra/releases/tag/v0.1.0
