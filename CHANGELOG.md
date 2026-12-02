# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-02

### Added
- Series/Parallel pipeline runner on top of Mojo `asyncrt` with compile-time and runtime combinators, fallible stages, resilience (retry, timeout, fallback), stateful/async stages, executors, and introspection.
- GIL-free native Mojo C-ABI v1 stages (`TaskGroup`, `map_list`, `native_stage`, fused chains) and Python hybrid async/bounded streaming support.
- Arrow C Data Interface columnar support and optional MAX GPU stage execution.
- Portable Hatchling wheel build hook (`mojo_mostra.so`) and GitHub Actions CI/CD workflows for PyPI Trusted Publishing and GitHub Releases.

[Unreleased]: https://github.com/IbarraSamuel/mostra/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/IbarraSamuel/mostra/releases/tag/v0.1.0
