# Project guidance

This repository is a minimal, readable proof of concept for prefill-based classification on memory-constrained Apple Silicon. Its central demonstration runs dense Qwen3.5-27B BF16 on a 16 GiB Mac using two GPU backends: per-matrix streaming (with bounded asynchronous prefetch) and per-layer streaming from SSD. Preserve support for other compatible model sizes and document the models actually tested.

## Design

- Keep the repository small, tidy and easy to understand. Prefer deleting unnecessary code over adding abstractions, modes or dependencies.
- The only supported execution backends are per-matrix and per-layer streaming; do not add a resident-model backend or reference.
- Keep both streaming backends functional, including batching, length bucketing, shared-prefix reuse and the class-only output head.
- Read model dimensions from configuration where supported. Preserve compatibility with existing checkpoints and repacked layer models.
- Keep prompts and class definitions outside the code. The bundled PubMed dataset is the benchmark input.
- Preserve meaningful measurements and results. Distinguish logical reads from physical SSD traffic and MLX allocator memory from total system memory.
- Make dependencies portable and keep machine-specific paths out of defaults and documentation examples.
- Keep the README a concise, human-readable executable summary with working setup and run commands.

## Changes and verification

- Prefer simple, explicit code and existing project logic. Avoid unrelated changes and generated artifacts.
- Test changes through their normal entry points. Run relevant tests and verify numerical parity when changing inference, batching, weight loading or output scoring.
- Validate GPU behavior on native Apple Silicon when available. State clearly what was not tested.
- Report measurements with model, precision, backend, batch size and workload. Do not claim classification accuracy without ground-truth labels.
