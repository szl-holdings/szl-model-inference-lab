# Python / Lean / Rust / Coffee / Material boundary audit

The estate uses a practical boundary rather than pretending every repository implements every language.

- Python backend: this repository owns the FastAPI governed runtime, artifact verification, receipts, and public projection.
- Lean and Rust verification: the estate's cross-language verification leader is szl-holdings/frontier-unification; this inference service consumes its checked outputs as evidence and does not silently reimplement them.
- CoffeeScript/JavaScript frontend surface: this repository serves a small static HTML/CSS/JavaScript design layer. No CoffeeScript compiler or generated CoffeeScript bundle is present in the pinned source tree, so none is claimed.
- Material design layer: szl/szl-design-system.css is the local visual contract; it is served as a static asset and tested with the governed app.

The audit therefore keeps language ownership explicit: Python runs the service, Lean/Rust prove the cross-repo invariants, and the browser layer remains a bounded presentation surface. A missing language in a repository is classified as intentional scope, not as an automatic wiring failure.
