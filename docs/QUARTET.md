# Language quartet boundary

This Space is Python-first because its measured responsibility is model loading, bounded inference, and an evidence-bearing HTTP/UI surface.

- **Python** owns the runtime contract, lazy model loading, validation, and tests.
- **Material-style UI** is applied through the Gradio presentation layer so the Space remains deployable on the HF runtime.
- **Rust** is reserved for a measured performance or systems sidecar; introducing an unused native dependency would make the Space harder to build and audit.
- **Lean** is reserved for a formal verification sidecar when a theorem or proof obligation is defined; it is not represented as a decorative dependency.

The quartet is therefore explicit and auditable. Each language enters when its acceptance check exists, with its own receipt and rollback path.
