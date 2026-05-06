"""
LLM client.
Supports:
  - OpenAI or any OpenAI-compatible backend such as Ollama or vLLM
  - mock mode for offline pipeline tests when no API key is available, using a simple extractive answer simulator
"""
import logging
import math
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from qa_shared.prompts import (
    INTERMEDIATE_ANSWER_GENERATION_SYSTEM_PROMPT,
    format_answer_prompt,
    format_intermediate_answer_prompt,
    format_query_generation_prompt,
    get_query_generation_system_prompt,
)

logger = logging.getLogger(__name__)

SELF_EVAL_PROMPT = """\
You are an answer-quality judge. Given the question, context, and candidate answer, return an integer score from 1 to 5:
- 1 = clearly wrong or irrelevant
- 2 = likely wrong
- 3 = partially correct or incomplete
- 4 = mostly correct
- 5 = highly correct and complete

Output only one number (1/2/3/4/5), with no other text.

Question: {question}

Retrieved context:
{context}

Candidate answer: {answer}

Score:"""


class LLMClient:
    def __init__(self, config):
        self.cfg = config
        self._client = None
        self._mock = False

        use_local_compat = bool(config.api_base)
        key_missing = not config.api_key or config.api_key in ("EMPTY", "")

        if key_missing and not use_local_compat:
            logger.warning(
                "No API key and no OPENAI_API_BASE detected; using mock mode with extractive answers."
                "For cloud APIs, set OPENAI_API_KEY in .env; "
                "for local Ollama, set OPENAI_API_BASE such as http://localhost:11434/v1."
            )
            self._mock = True
        else:
            try:
                from openai import OpenAI

                # OpenAI-compatible interfaces such as Ollama usually accept any non-empty api_key.
                api_key = config.api_key if not key_missing else "ollama"
                kwargs: Dict = {"api_key": api_key}
                if config.api_base:
                    kwargs["base_url"] = config.api_base
                self._client = OpenAI(**kwargs)
            except ImportError:
                logger.warning("The openai package is not installed; falling back to mock mode.")
                self._mock = True

    def _chat_completion(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        extract_features: bool = False,
        n: int = 1,
    ):
        kwargs = dict(
            model=self.cfg.model_name,
            messages=messages,
            max_tokens=max_tokens if max_tokens is not None else self.cfg.max_tokens,
            temperature=self.cfg.temperature if temperature is None else float(temperature),
            n=max(1, int(n)),
        )
        if extract_features:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 5
        try:
            return self._client.chat.completions.create(**kwargs), extract_features
        except Exception as e_inner:
            if extract_features:
                logger.warning(
                    "Request with logprobs failed (%s); retrying without logprobs because some local services do not support them.",
                    e_inner,
                )
                kwargs.pop("logprobs", None)
                kwargs.pop("top_logprobs", None)
                return self._client.chat.completions.create(**kwargs), False
            raise

    # ──────────────────────────────────────────────────────────
    def generate(
        self,
        question: str,
        context: str,
        extract_features: bool = True,
    ) -> Dict:
        """
        Call the LLM to generate an answer and extract confidence features.

        Returns a dictionary:
          answer       : str   generated answer text
          mean_logprob : float mean token log probability; higher means more confident
          entropy      : float mean entropy estimated from top logprobs; lower means more confident
          token_count  : int   number of generated tokens
        """
        prompt = format_answer_prompt(question=question, context=context)
        if self._mock:
            return self._mock_generate(context)

        try:
            response, extract_features = self._chat_completion(
                [{"role": "user", "content": prompt}],
                extract_features=extract_features,
            )
            answer = (response.choices[0].message.content or "").strip()
            mean_logprob, entropy, token_count = self._extract_features(
                response.choices[0].logprobs
            )
            if not extract_features:
                mean_logprob, entropy, token_count = 0.0, 0.0, len(answer.split())
            return {
                "answer": answer,
                "mean_logprob": mean_logprob,
                "entropy": entropy,
                "token_count": token_count,
            }
        except Exception as e:
            logger.error("LLM call failed: %s; falling back to mock.", e)
            return self._mock_generate(context)

    def generate_n(
        self,
        question: str,
        context: str,
        n: int,
        temperature: float,
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Generate n completions in one request for Pass 1 semantic entropy / self-consistency, aligned with Stage 1 temperature and n.
        Return (answers, meta); meta includes token_count (roughly per completion), latency_ms, and answer_logprob.
        answer_logprob corresponds to the mean token logprob of the first sampled answer, usually the current Stage 1 answer.
        """
        prompt = format_answer_prompt(question=question, context=context)
        n = max(1, int(n))
        t0 = time.perf_counter()

        if self._mock:
            base = self._mock_generate(context)["answer"]
            rng = random.Random(hash(context) & 0xFFFFFFFF)
            out: List[str] = []
            parts = base.split()
            for _ in range(n):
                if len(parts) <= 2:
                    out.append(base)
                else:
                    k = max(1, int(len(parts) * rng.uniform(0.6, 1.0)))
                    shuffled = parts[:]
                    rng.shuffle(shuffled)
                    out.append(" ".join(shuffled[:k]))
            lat = (time.perf_counter() - t0) * 1000.0
            tc = max(1, sum(len(a.split()) for a in out) // n)
            return out, {"token_count": float(tc), "latency_ms": lat, "answer_logprob": -1.0}

        try:
            try:
                response, used_logprobs = self._chat_completion(
                    [{"role": "user", "content": prompt}],
                    temperature=float(temperature),
                    extract_features=True,
                    n=n,
                )
            except Exception as e_inner:
                logger.warning(
                    "Batched n=%d request failed (%s); retry without logprobs first, then fall back to one-by-one sampling.",
                    n,
                    e_inner,
                )
                try:
                    response, used_logprobs = self._chat_completion(
                        [{"role": "user", "content": prompt}],
                        temperature=float(temperature),
                        extract_features=False,
                        n=n,
                    )
                except Exception:
                    texts = []
                    tok_sum = 0
                    for _ in range(n):
                        one, _ = self._chat_completion(
                            [{"role": "user", "content": prompt}],
                            temperature=float(temperature),
                            extract_features=False,
                        )
                        texts.append((one.choices[0].message.content or "").strip())
                        u = getattr(one, "usage", None)
                        if u is not None and getattr(u, "completion_tokens", None):
                            tok_sum += int(u.completion_tokens)
                    lat = (time.perf_counter() - t0) * 1000.0
                    tc = tok_sum / max(1, n) if tok_sum else float(len(texts[0].split()) if texts else 1)
                    return texts, {"token_count": tc, "latency_ms": lat, "answer_logprob": 0.0}

            texts = [(c.message.content or "").strip() for c in response.choices]
            u = getattr(response, "usage", None)
            ct = int(getattr(u, "completion_tokens", 0) or 0) if u is not None else 0
            tc = (ct / float(n)) if ct > 0 else float(len(texts[0].split()) if texts else 1)
            first_logprob = self._extract_mean_logprob_from_choice(response.choices[0]) if (texts and used_logprobs) else 0.0
            lat = (time.perf_counter() - t0) * 1000.0
            return texts, {"token_count": tc, "latency_ms": lat, "answer_logprob": first_logprob}
        except Exception as e:
            logger.error("generate_n failed: %s; falling back to mock.", e)
            base = self._mock_generate(context)["answer"]
            rng = random.Random(42)
            parts = base.split()
            out: List[str] = []
            for _ in range(n):
                if len(parts) <= 2:
                    out.append(base)
                else:
                    k = max(1, int(len(parts) * rng.uniform(0.6, 1.0)))
                    shuffled = parts[:]
                    rng.shuffle(shuffled)
                    out.append(" ".join(shuffled[:k]))
            lat = (time.perf_counter() - t0) * 1000.0
            tc = max(1, sum(len(a.split()) for a in out) // n)
            return out, {"token_count": float(tc), "latency_ms": lat, "answer_logprob": -1.0}

    def generate_intermediate_answer(self, question: str, document: str) -> str:
        prompt = format_intermediate_answer_prompt(question=question, document=document)
        if self._mock:
            return self._mock_generate(document)["answer"]
        try:
            response, _ = self._chat_completion(
                [
                    {"role": "system", "content": INTERMEDIATE_ANSWER_GENERATION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                extract_features=False,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as e:
            logger.error("intermediate-answer call failed: %s; falling back to mock.", e)
            return self._mock_generate(document)["answer"]

    def generate_follow_up_query(self, question: str, trace: str, retriever_backend: str) -> str:
        user_prompt = format_query_generation_prompt(question=question, trace=trace)
        if self._mock:
            return question
        try:
            response, _ = self._chat_completion(
                [
                    {"role": "system", "content": get_query_generation_system_prompt(retriever_backend)},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=128,
                temperature=0.0,
                extract_features=False,
            )
            text = (response.choices[0].message.content or "").strip()
            return self._extract_query(text, question)
        except Exception as e:
            logger.error("follow-up query call failed: %s; falling back to the original question.", e)
            return question

    def self_evaluate_score(self, question: str, context: str, answer: str) -> float:
        """Ask the model to score the current answer from 1 to 5; return 0 on failure."""
        if self._mock:
            return 0.0
        prompt = SELF_EVAL_PROMPT.format(
            question=question,
            context=context,
            answer=answer,
        )
        try:
            response = self._client.chat.completions.create(
                model=self.cfg.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8,
                temperature=0.0,
            )
            text = (response.choices[0].message.content or "").strip()
            m = re.search(r"([1-5])", text) if text else None
            if not m:
                return 0.0
            return float(int(m.group(1)))
        except Exception as e:
            logger.warning("self_evaluate_score call failed: %s", e)
            return 0.0

    # ──────────────────────────────────────────────────────────
    @staticmethod
    def _extract_mean_logprob_from_choice(choice) -> float:
        lp_obj = getattr(choice, "logprobs", None)
        mean_lp, _, _ = LLMClient._extract_features(lp_obj)
        return float(mean_lp)

    @staticmethod
    def _extract_query(text: str, fallback: str) -> str:
        line = text.strip().splitlines()[0].strip() if text.strip() else ""
        if not line:
            return fallback
        line = re.sub(r"^(follow[\s-]*up:\s*)", "", line, flags=re.IGNORECASE).strip()
        return line or fallback

    # ──────────────────────────────────────────────────────────
    @staticmethod
    def _extract_features(logprobs_obj) -> tuple:
        """Extract mean log probability and entropy from an OpenAI logprobs object."""
        if logprobs_obj is None or not logprobs_obj.content:
            return 0.0, 0.0, 0

        token_logprobs = []
        token_entropies = []

        for tok in logprobs_obj.content:
            lp = tok.logprob
            token_logprobs.append(lp)

            if tok.top_logprobs:
                raw_lps = np.array([t.logprob for t in tok.top_logprobs])
                # Estimate entropy after softmax-normalizing top-k probabilities.
                log_probs_shifted = raw_lps - raw_lps.max()
                probs = np.exp(log_probs_shifted)
                probs /= probs.sum()
                entropy_val = float(-np.sum(probs * np.log(probs + 1e-12)))
                token_entropies.append(entropy_val)

        mean_logprob = float(np.mean(token_logprobs)) if token_logprobs else 0.0
        mean_entropy = float(np.mean(token_entropies)) if token_entropies else 0.0
        return mean_logprob, mean_entropy, len(token_logprobs)

    @staticmethod
    def _mock_generate(context: str) -> Dict:
        """Offline simulation: extract the first noun phrase from context as the answer."""
        words = context.split()
        answer = " ".join(words[:3]) if len(words) >= 3 else context[:20]
        return {
            "answer": answer,
            "mean_logprob": -1.0,
            "entropy": 1.5,
            "token_count": len(answer.split()),
        }
