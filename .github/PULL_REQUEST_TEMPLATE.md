## Summary

<!-- Briefly describe what this PR changes and why. -->

## Related Issue

Closes #

## Component Scope

- [ ] `core/` (preprocessing, detector, counter, CLI, MCP)
- [ ] `web/backend/` and/or `cfu-counter-backend/`
- [ ] `web/frontend/`
- [ ] `mobile/`
- [ ] `cnn/` / `yolo/` / `scripts/`
- [ ] `evals/` / `docs/` / CI

## Verification Checklist (Matches CI)

- [ ] `ruff check core tests evals web/backend cfu-counter-backend` passes with zero errors
- [ ] `mypy core` passes with zero errors
- [ ] `pytest -v` passes offline at repo root (including cross-component parity tests)
- [ ] `(cd web/backend && pytest -v)` and `(cd cfu-counter-backend && pytest -v)` pass
- [ ] `python evals/run_evals.py --strict` passes all regression thresholds
- [ ] `(cd web/frontend && npm run lint && npm test && npm run build)` passes
- [ ] `python scripts/validate_skill.py` and `python -m build` succeed (if packaging/skills touched)
- [ ] No secrets, model weights (`.pt`, `.pth`, `.onnx`), datasets, or `.db` files were committed
