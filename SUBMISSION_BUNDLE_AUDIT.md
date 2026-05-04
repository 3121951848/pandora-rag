# Submission Bundle Audit

This file records the expected contents and exclusions for the lightweight
Pandora-RAG submission bundle. It is meant to be checked immediately before
freezing the anonymized supplement or any later public release.

## Include

| Item | Current source path | Public-release status |
| --- | --- | --- |
| Pandora-RAG method code | `pandora_rag/` | Include under the bundle-level Apache-2.0 `LICENSE` and `NOTICE`. |
| Paper analysis utilities | `analysis_tools/` | Include under the bundle-level Apache-2.0 `LICENSE` and `NOTICE`. |
| Dependency list | `requirements.txt` | Include. |
| Environment template | `.env.example` | Include only after confirming that it contains no credentials. |
| License, notice, and reproducibility files | `LICENSE`, `NOTICE`, `THIRD_PARTY.md`, `REPRODUCIBILITY.md` | Include. |
| Deterministic split manifests | `repro/splits/*_seed42_manifest.json` | Include in the supplement. |
| Compact paper summaries | `results/*.csv`, `results/*.json` | Include only compact CSV/JSON summaries needed to trace the paper tables and figures. Do not include raw result dumps, caches, checkpoints, or model outputs. |
| Stop-RAG alignment notes | Pandora-authored notes, scripts, and summary CSVs in `results/` | Include only Pandora-authored alignment notes and result summaries. |
| Public-bundle staging helper | `scripts/freeze_public_bundle.ps1` | Include as a convenience script. It stages a public-release-shaped directory and checks that the copied Stop-RAG subtree is absent. |

## Exclude

| Item | Reason |
| --- | --- |
| `baselines/stop_rag_pandora/` | Third-party-derived comparison subtree. The final public bundle should not redistribute or relicense this copied tree. |
| Benchmark datasets | Upstream dataset terms apply; provide citations, manifests, and preparation instructions instead. |
| Model weights and indexes | Users should obtain them from the upstream providers under their own terms. |
| Caches, checkpoints, logs, raw rollouts, and raw result dumps | Too large for the lightweight supplement and not needed for paper-table traceability. |
| Credentials or local machine paths | Not appropriate for anonymized submission or public release. |

## Final Checks

- `README.md`, `THIRD_PARTY.md`, Appendix asset table, and checklist answers all describe the same release boundary.
- `REPRODUCIBILITY.md` gives exact full-run and smoke-run commands, data/model access instructions, and the Stop-RAG regeneration boundary.
- The frozen public bundle excludes `baselines/stop_rag_pandora/`.
- The three split-manifest files named in the appendix are present under `repro/splits/`.
- Compact result summaries in `results/` are referenced by an analysis script or paper table/figure.
- The bundle-level `LICENSE` applies only to Pandora-authored code unless another file explicitly says otherwise.
