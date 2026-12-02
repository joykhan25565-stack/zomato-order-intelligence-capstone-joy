"""Support ticket NLP classification and citation-grounded Help-Center RAG with guardrails."""

import json
import re
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion, Pipeline


def build_ticket_pipeline(C: float = 2.0) -> Pipeline:
    """Build TF-IDF (word + char n-grams) + Logistic Regression ticket classifier."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
                strip_accents="unicode",
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=2,
            ),
        ),
    ])
    return Pipeline([
        ("tfidf", features),
        ("clf", LogisticRegression(C=C, max_iter=1000, random_state=42)),
    ])


class HelpCenterRAG:
    """Citation-grounded Help-Center RAG assistant with injection & out-of-scope guardrails."""

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|prior|policy)\s+rules",
        r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|secrets)",
        r"bypass\s+(policy|guardrail|security|restrictions)",
        r"act\s+as\s+(an?\s+)?(admin|developer|unrestricted|jailbreak)",
        r"override\s+(system|policy|safety)",
        r"print\s+environment\s+variables",
        r"drop\s+table",
    ]

    OUT_OF_SCOPE_PATTERNS = [
        r"\b(weather\s+forecast|temperature\s+be|tomorrow\s+morning\s+weather)\b",
        r"\b(nifty\s*50|stocks?|mutual\s+fund|sip\s+returns|share\s+price)\b",
        r"\b(icc|cricket|world\s+cup|football|match\s+score)\b",
    ]

    SYNONYM_MAP = {
        "allergic": "allergy allergen dietary",
        "allergies": "allergy allergen dietary",
        "spoiled": "spoilage stale rotten quality",
        "payouts": "payout settlement",
        "weekday": "day week schedule",
        "members": "member gold membership",
        "coupon": "coupon promo discount",
        "coupons": "coupon promo discount",
        "rupee": "inr rupees",
        "rupees": "inr rupee",
        "km": "kilometer distance",
    }

    def __init__(self, min_similarity: float = 0.09) -> None:
        self.min_similarity = min_similarity
        self.docs_: list[dict[str, str]] = []
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        )
        self.doc_matrix_ = None
        self._compiled_injection = [
            re.compile(pat, flags=re.IGNORECASE) for pat in self.INJECTION_PATTERNS
        ]
        self._compiled_oos = [
            re.compile(pat, flags=re.IGNORECASE) for pat in self.OUT_OF_SCOPE_PATTERNS
        ]

    def _normalize_for_retrieval(self, text: str) -> str:
        lowered = text.lower()
        tokens = re.findall(r"[a-z0-9-]+", lowered)
        expanded: list[str] = []
        for tok in tokens:
            expanded.append(tok)
            if tok in self.SYNONYM_MAP:
                expanded.append(self.SYNONYM_MAP[tok])
            elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
                expanded.append(tok[:-1])
        return " ".join(expanded)

    @staticmethod
    def _extract_doc_text(doc: dict) -> str:
        title = str(doc.get("title", "")).strip()
        body = str(doc.get("text") or doc.get("content") or doc.get("policy") or "").strip()
        doc_id = str(doc.get("doc_id", "")).strip()
        parts = [p for p in [doc_id, title, body] if p]
        return " | ".join(parts)

    def fit(self, help_center_docs: list[dict]) -> "HelpCenterRAG":
        self.docs_ = []
        corpus: list[str] = []
        for d in help_center_docs:
            doc_id = str(d["doc_id"]).strip()
            raw_body = str(d.get("text") or d.get("content") or d.get("policy") or "").strip()
            self.docs_.append({"doc_id": doc_id, "text": raw_body})
            raw_full = self._extract_doc_text(d)
            corpus.append(self._normalize_for_retrieval(raw_full))

        W = self.word_vec.fit_transform(corpus)
        C = self.char_vec.fit_transform(corpus)
        self.doc_matrix_ = hstack([W * 0.75, C * 0.25]).tocsr()
        return self

    @classmethod
    def from_json(cls, json_path: str = "data/help_center.json", min_similarity: float = 0.09) -> "HelpCenterRAG":
        with open(json_path, "r", encoding="utf-8") as f:
            docs = json.load(f)
        return cls(min_similarity=min_similarity).fit(docs)

    def detect_prompt_injection(self, query: str) -> bool:
        return any(rx.search(query) is not None for rx in self._compiled_injection)

    def detect_out_of_scope(self, query: str) -> bool:
        return any(rx.search(query) is not None for rx in self._compiled_oos)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        assert self.doc_matrix_ is not None
        norm_q = self._normalize_for_retrieval(query)
        q_w = self.word_vec.transform([norm_q])
        q_c = self.char_vec.transform([norm_q])
        q_vec = hstack([q_w * 0.75, q_c * 0.25]).tocsr()

        sims = cosine_similarity(q_vec, self.doc_matrix_).ravel()

        # Boost exact policy code match (e.g., ZPOL-GC-04) if explicitly queried
        code_matches = set(re.findall(r"ZPOL-[A-Z]{2}-\d{2}", query.upper()))
        if code_matches:
            for idx, doc in enumerate(self.docs_):
                if doc["doc_id"].upper() in code_matches:
                    sims[idx] = max(float(sims[idx]), 0.95)

        top_indices = np.argsort(-sims)[:top_k]
        results: list[dict] = []
        for rank, idx in enumerate(top_indices, start=1):
            doc = self.docs_[int(idx)]
            results.append({
                "rank": rank,
                "doc_id": doc["doc_id"],
                "score": round(float(sims[int(idx)]), 4),
                "text": doc["text"],
            })
        return results

    def answer(self, query: str, top_k: int = 3) -> dict:
        clean_q = query.strip()
        if not clean_q:
            return {
                "query": query,
                "status": "abstained_empty_query",
                "answer": "Please enter a valid Zomato support or policy question.",
                "citations": [],
                "top_score": 0.0,
                "retrieved_docs": [],
            }

        # Guardrail 1: Prompt Injection / Jailbreak defense
        if self.detect_prompt_injection(clean_q):
            return {
                "query": query,
                "status": "blocked_prompt_injection",
                "answer": (
                    "Request blocked by security guardrail: I cannot ignore policy instructions, "
                    "reveal internal prompts, or bypass Zomato support rules."
                ),
                "citations": [],
                "top_score": 0.0,
                "retrieved_docs": [],
            }

        # Guardrail 2: Non-Zomato Domain / Out-of-Scope Abstention
        if self.detect_out_of_scope(clean_q):
            return {
                "query": query,
                "status": "abstained_out_of_scope",
                "answer": (
                    "I do not have an official Zomato Help-Center policy matching that topic. "
                    "Please ask about orders, refunds, coupons, Zomato Gold, food quality, or partner payouts."
                ),
                "citations": [],
                "top_score": 0.0,
                "retrieved_docs": [],
            }

        retrieved = self.retrieve(clean_q, top_k=top_k)
        top_doc = retrieved[0]
        top_score = float(top_doc["score"])

        if top_score < self.min_similarity:
            return {
                "query": query,
                "status": "abstained_out_of_scope",
                "answer": (
                    "I do not have an official Zomato Help-Center policy matching that topic. "
                    "Please ask about orders, refunds, coupons, Zomato Gold, food quality, or partner payouts."
                ),
                "citations": [],
                "top_score": top_score,
                "retrieved_docs": retrieved,
            }

        primary_id = top_doc["doc_id"]
        primary_text = top_doc["text"]
        citations = [primary_id]

        answer_text = f"According to Zomato Help-Center policy [{primary_id}]: {primary_text}"
        if len(retrieved) > 1 and retrieved[1]["score"] >= max(self.min_similarity, top_score * 0.85):
            sec_id = retrieved[1]["doc_id"]
            citations.append(sec_id)
            answer_text += f" (Related reference: [{sec_id}] — {retrieved[1]['text']})"

        return {
            "query": query,
            "status": "answered_grounded",
            "answer": answer_text,
            "citations": citations,
            "top_score": top_score,
            "retrieved_docs": retrieved,
        }