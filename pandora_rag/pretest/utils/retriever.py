"""Document retrieval: BM25, plus Contriever-MS MARCO recall with BGE cross-encoder reranking."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer


class BM25Retriever:
    """Run BM25 retrieval over a document set, with stepwise exclusion of already retrieved documents."""

    def __init__(self, documents: List[str]):
        self.documents = documents
        tokenized = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(
        self,
        query: str,
        k: int = 1,
        exclude_indices: Optional[List[int]] = None,
    ) -> Tuple[List[str], List[float], List[int]]:
        """
        Return (document list, BM25 score list, document index list).
        exclude_indices: document indices already retrieved and excluded from this step.
        """
        exclude = set(exclude_indices or [])
        scores = self.bm25.get_scores(query.lower().split())

        ranked = sorted(
            [(i, s) for i, s in enumerate(scores) if i not in exclude],
            key=lambda x: x[1],
            reverse=True,
        )[:k]

        indices = [i for i, _ in ranked]
        retrieved_docs = [self.documents[i] for i in indices]
        retrieved_scores = [s for _, s in ranked]
        return retrieved_docs, retrieved_scores, indices


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


class ContrieverBgeRetriever:
    """
Two-stage retrieval: Contriever dual-encoder vector scoring for a shortlist, then bge-reranker cross-encoder reranking to pick top 1.
    Call ``prepare_docs`` at the start of each sample to cache passage vectors; queries change by step and include current_answer concatenation.
    """

    def __init__(
        self,
        contriever_model: str = "facebook/contriever-msmarco",
        reranker_model: str = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        shortlist_k: int = 32,
        rerank_batch_size: int = 8,
        contriever_max_length: int = 512,
        rerank_max_length: int = 512,
    ) -> None:
        dev = (device or "").strip()
        if not dev:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        self.shortlist_k = max(1, int(shortlist_k))
        self.rerank_batch_size = max(1, int(rerank_batch_size))
        self.contriever_max_length = int(contriever_max_length)
        self.rerank_max_length = int(rerank_max_length)

        self._ctok = AutoTokenizer.from_pretrained(contriever_model)
        self._cmodel = AutoModel.from_pretrained(contriever_model)
        self._cmodel.to(self.device)
        self._cmodel.eval()

        self._rtok = AutoTokenizer.from_pretrained(reranker_model)
        self._rmodel = AutoModelForSequenceClassification.from_pretrained(reranker_model)
        self._rmodel.to(self.device)
        self._rmodel.eval()

        self._docs_pool: List[str] = []
        self._doc_emb: Optional[torch.Tensor] = None

    @torch.inference_mode()
    def _encode_contriever_batch(self, texts: Sequence[str]) -> torch.Tensor:
        out_chunks: List[torch.Tensor] = []
        for i in range(0, len(texts), self.rerank_batch_size):
            batch = list(texts[i : i + self.rerank_batch_size])
            enc = self._ctok(
                batch,
                padding=True,
                truncation=True,
                max_length=self.contriever_max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            mo = self._cmodel(**enc)
            pooled = _mean_pool(mo.last_hidden_state, enc["attention_mask"])
            pooled = F.normalize(pooled, p=2, dim=1)
            out_chunks.append(pooled)
        return torch.cat(out_chunks, dim=0)

    def prepare_docs(self, docs_pool: List[str]) -> None:
        """Call once when the document set is fixed within a question to precompute Contriever passage vectors."""
        self._docs_pool = list(docs_pool)
        if not self._docs_pool:
            self._doc_emb = None
            return
        self._doc_emb = self._encode_contriever_batch(self._docs_pool)

    def encode_docs(
        self, docs_pool: List[str]
    ) -> Tuple[List[str], Optional[torch.Tensor]]:
        """Encode documents and return (docs_copy, doc_emb) without modifying instance state; thread-safe.
        Use with retrieve_top1 docs_pool/doc_emb parameters; no lock required."""
        if not docs_pool:
            return list(docs_pool), None
        emb = self._encode_contriever_batch(docs_pool)
        return list(docs_pool), emb

    @torch.inference_mode()
    def retrieve_top1(
        self,
        query: str,
        used: List[int],
        docs_pool: Optional[List[str]] = None,
        doc_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[str, float, int]:
        """Return the highest reranked unused document and its reranker score.

        docs_pool / doc_emb can be precomputed by encode_docs() and passed in for thread-safe stateless mode.
        If omitted, fall back to the shared state cached by prepare_docs(), for single-thread mode.
        """
        _pool = docs_pool if docs_pool is not None else self._docs_pool
        _emb = doc_emb if doc_emb is not None else self._doc_emb
        if not _pool or _emb is None:
            return "", 0.0, -1
        exclude = set(used)
        cand_idx = [i for i in range(len(_pool)) if i not in exclude]
        if not cand_idx:
            return "", 0.0, -1

        q_emb = self._encode_contriever_batch([query])
        sub = _emb[torch.tensor(cand_idx, device=self.device)]
        dense_scores = (q_emb @ sub.T).squeeze(0)

        m = len(cand_idx)
        cap = min(self.shortlist_k, m)
        if cap < m:
            top_rel = torch.topk(dense_scores, k=cap, largest=True).indices.tolist()
            shortlist = [cand_idx[j] for j in top_rel]
        else:
            shortlist = cand_idx

        pairs = [[query, _pool[i]] for i in shortlist]
        all_scores: List[float] = []
        for s in range(0, len(pairs), self.rerank_batch_size):
            chunk = pairs[s : s + self.rerank_batch_size]
            enc = self._rtok(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.rerank_max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self._rmodel(**enc).logits.view(-1).float()
            all_scores.extend(logits.detach().cpu().tolist())

        j_best = int(max(range(len(all_scores)), key=lambda j: all_scores[j]))
        doc_i = shortlist[j_best]
        return _pool[doc_i], float(all_scores[j_best]), doc_i
