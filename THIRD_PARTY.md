# Third-Party Assets and Handling

This file records the intended handling of the major third-party assets used by
the Pandora-RAG paper bundle. It is a lightweight audit aid for the anonymized
submission package rather than a substitute for the upstream licenses. Exact
environment, data/model access, and reproduction commands are in
`REPRODUCIBILITY.md`.

## Internal Comparison Subtrees Excluded From Final Public Release

| Asset | Scope in this bundle | Current handling |
| --- | --- | --- |
| `baselines/stop_rag_pandora/` | Repo-aligned comparison code and README used for the paper's Stop-RAG evaluation | Treat as third-party-derived material that is not relicensed by the bundle-level `LICENSE`. The intended final public bundle excludes this copied subtree and instead releases only Pandora-authored alignment notes, run scripts, and result summaries. |

## External Assets Not Redistributed

| Asset | Version / identity used by the project | License / terms | Handling in this bundle |
| --- | --- | --- | --- |
| HotpotQA | Project uses deterministic seed-42 manifests for the benchmark split | CC BY-SA 4.0 | Not redistributed. Only manifests and preparation instructions are included in `REPRODUCIBILITY.md`. |
| MuSiQue | Project uses MuSiQue v1.0 style benchmark files | CC BY 4.0 (upstream release) | Not redistributed. Only manifests and preparation instructions are included in `REPRODUCIBILITY.md`. |
| 2WikiMultiHopQA | Project uses the public 2Wiki release referenced in the paper | Apache-2.0 | Not redistributed. Only manifests and preparation instructions are included in `REPRODUCIBILITY.md`. |
| `meta-llama/Meta-Llama-3.1-8B-Instruct` | Generator and hidden-state backbone | Llama 3.1 Community License | Not redistributed. Users obtain access separately under upstream terms. |
| `facebook/contriever-msmarco` | Dense retriever used by the aligned pipeline | Upstream model / repository terms | Not redistributed. Users obtain weights and caches separately. |
| `BAAI/bge-reranker-v2-m3` | Reranker used by the aligned pipeline | Apache-2.0 | Not redistributed. Users obtain weights separately. |

## Bundle-Authored Assets

| Asset | Intended license |
| --- | --- |
| Pandora-RAG method code in `pandora_rag/` | Apache-2.0 |
| Pandora-authored analysis utilities in `analysis_tools/` | Apache-2.0 |

The paper's author-created figures are handled outside this code directory and
are intended for release under CC BY 4.0 in the paper package.
