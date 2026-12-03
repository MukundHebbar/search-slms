"""
Two-stage searcher: FAISS dense retrieval followed by Qwen3-Reranker cross-encoder reranking.
"""

import logging
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .faiss_searcher import FaissSearcher

logger = logging.getLogger(__name__)

# Prompt format from the Qwen3-Reranker model card.
RERANK_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class RerankSearcher(FaissSearcher):
    @classmethod
    def parse_args(cls, parser):
        super().parse_args(parser)
        parser.add_argument(
            "--rerank-model",
            default="Qwen/Qwen3-Reranker-0.6B",
            help="Reranker model (default: Qwen/Qwen3-Reranker-0.6B)",
        )
        parser.add_argument(
            "--rerank-depth",
            type=int,
            default=50,
            help="Number of first-stage candidates to rerank (default: 50)",
        )
        parser.add_argument(
            "--rerank-doc-max-tokens",
            type=int,
            default=2048,
            help="Document tokens fed to the reranker (default: 2048)",
        )
        parser.add_argument(
            "--rerank-batch-size",
            type=int,
            default=8,
            help="Reranker batch size (default: 8)",
        )
        parser.add_argument(
            "--rerank-instruction",
            default="Given a web search query, retrieve relevant passages that answer the query",
            help="Instruction passed to the reranker",
        )

    def __init__(self, args):
        super().__init__(args)
        self._load_reranker()

    def _load_reranker(self) -> None:
        logger.info(f"Loading reranker: {self.args.rerank_model}")
        self.rr_tokenizer = AutoTokenizer.from_pretrained(
            self.args.rerank_model, padding_side="left"
        )
        self.rr_model = (
            AutoModelForCausalLM.from_pretrained(
                self.args.rerank_model,
                torch_dtype=torch.bfloat16,
                attn_implementation=self.args.attn_implementation,
            )
            .to("cuda" if torch.cuda.is_available() else "cpu")
            .eval()
        )
        self.yes_id = self.rr_tokenizer.convert_tokens_to_ids("yes")
        self.no_id = self.rr_tokenizer.convert_tokens_to_ids("no")
        self.prefix_ids = self.rr_tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
        self.suffix_ids = self.rr_tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)

    @torch.no_grad()
    def _rerank_scores(self, query: str, docs: List[str]) -> List[float]:
        tok = self.rr_tokenizer
        head = f"<Instruct>: {self.args.rerank_instruction}\n<Query>: {query}\n<Document>: "
        head_ids = tok.encode(head, add_special_tokens=False)
        seqs = []
        for doc in docs:
            doc_ids = tok.encode(doc, add_special_tokens=False)[: self.args.rerank_doc_max_tokens]
            seqs.append(self.prefix_ids + head_ids + doc_ids + self.suffix_ids)

        scores: List[float] = []
        for i in range(0, len(seqs), self.args.rerank_batch_size):
            batch = tok.pad(
                {"input_ids": seqs[i : i + self.args.rerank_batch_size]},
                padding=True,
                return_tensors="pt",
            ).to(self.rr_model.device)
            logits = self.rr_model(**batch).logits[:, -1, :]
            yes_no = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1)
            scores += torch.log_softmax(yes_no.float(), dim=1)[:, 1].exp().tolist()
        return scores

    def search(self, query: str, k: int = 10) -> List[Dict[str, Any]]:
        candidates = super().search(query, max(k, self.args.rerank_depth))
        scores = self._rerank_scores(query, [c["text"] for c in candidates])
        for cand, score in zip(candidates, scores):
            cand["first_stage_score"] = cand["score"]
            cand["score"] = score
        candidates.sort(key=lambda c: c["score"], reverse=True)
        return candidates[:k]

    @property
    def search_type(self) -> str:
        return "FAISS+Rerank"
