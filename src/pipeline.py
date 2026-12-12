"""Lab khởi tạo hệ thống và điều phối các kỹ thuật RAG.
RetrievalMixin và GenerationMixin cung cấp phương thức dùng chung.
"""
import os
from time import perf_counter
from importlib.metadata import version
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from .config import (EMBEDDING_MODEL, API_TIMEOUT, CHAT_MODEL, TEMPERATURE,
                     SEMANTIC_PERCENTILE, SEMANTIC_BUFFER)
from .indexing import load_documents, recursive_split, semantic_split, build_store
from .generation import GenerationMixin, basic_prompt, cited_prompt, grounded_prompt, rewrite_prompt
from .retrieval import RetrievalMixin, Ranking, rerank_prompt


class Lab(RetrievalMixin, GenerationMixin):
    """Một index Recursive; Semantic chỉ tạo theo yêu cầu thực nghiệm."""
    def __init__(self, args):
        self.args = args
        self.k, self.fetch_k = args.k, args.fetch_k
        self.size, self.overlap = args.size, args.overlap
        load_dotenv()
        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise RuntimeError("Hãy tạo .env chứa OPENAI_API_KEY.")
        self.embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, max_retries=2, request_timeout=API_TIMEOUT)
        self.llm = ChatOpenAI(model=CHAT_MODEL, temperature=TEMPERATURE, timeout=API_TIMEOUT, max_retries=2)
        self.documents = load_documents(args.data, args.skip_pages)
        self.page_texts = {(d.metadata["source"], d.metadata["page_number"]): d.page_content for d in self.documents}
        t = perf_counter()
        self.chunks = recursive_split(self.documents, self.page_texts, self.size, self.overlap)
        self.split_ms = (perf_counter()-t)*1000
        self.store, self.info = build_store(self.chunks, {"chunk_size": self.size, "overlap": self.overlap,
            "splitter_version": version("langchain-text-splitters")}, self.embeddings, args.db)
        self.chains = {name: prompt | self.llm | StrOutputParser() for name, prompt in
                       [("naive", basic_prompt), ("cited", cited_prompt), ("grounded", grounded_prompt)]}
        self.rewrite_chain = rewrite_prompt | self.llm | StrOutputParser()
        self.rerank_chain = rerank_prompt | self.llm.with_structured_output(Ranking, method="function_calling")
        self.semantic_store = None


    def build_semantic(self, percentile=SEMANTIC_PERCENTILE, buffer=SEMANTIC_BUFFER):
        t = perf_counter()
        self.semantic_chunks = semantic_split(self.documents, self.embeddings, self.page_texts, percentile, buffer)
        self.semantic_split_ms = (perf_counter()-t)*1000
        self.semantic_store, self.semantic_info = build_store(self.semantic_chunks,
            {"splitter": "semantic-sentence-v1", "percentile": percentile, "buffer": buffer},
            self.embeddings, self.args.db)
        return self.semantic_store


    def retrieve(self, question, mode="advanced", filt=None, dense_mode="similarity", threshold=None):
        trace = {"mode": mode}
        if mode in ("naive", "cited", "grounded", "dense"):
            docs = self.dense(question, filt=filt, mode=dense_mode, threshold=threshold)
        elif mode == "semantic":
            if self.semantic_store is None:
                self.build_semantic()
            docs = [d for d, dist in self.scored(question, filt=filt, store=self.semantic_store)
                    if threshold is None or 1-float(dist) >= threshold]
        elif mode == "mmr":
            docs = self.dense(question, filt=filt, mode="mmr", threshold=threshold)
        elif mode in ("bm25", "hybrid", "rerank", "rewrite", "advanced"):
            ensemble = self.make_hybrid(filt)
            if ensemble is None:
                return [], trace
            if mode == "bm25":
                docs = ensemble.retrievers[1].invoke(question)[:self.k]
            elif mode in ("hybrid", "rerank"):
                pool = self.hybrid_search(question, ensemble, filt, dense_mode, threshold)[:self.fetch_k]
                trace["candidates"] = len(pool)
                docs = self.rerank(question, pool) if mode == "rerank" else pool[:self.k]
            else:
                new_query = self.rewrite(question)
                trace["rewritten_query"] = new_query
                pool = self.rewritten_pool(question, new_query, ensemble, filt, dense_mode, threshold)
                trace["candidates"] = len(pool)
                docs = self.rerank(question, pool) if mode == "advanced" else pool[:self.k]
        else:
            raise ValueError(f"Mode không hợp lệ: {mode}")
        return docs, trace


    def ask(self, question, mode="advanced", **options):
        t = perf_counter()
        docs, trace = self.retrieve(question, mode, **options)
        retrieval_ms = (perf_counter()-t)*1000
        prompt = "naive" if mode in ("naive", "semantic") else "cited" if mode == "cited" else "grounded"
        answer = self.generate(question, docs, prompt)
        return {"answer": answer, "docs": docs, "trace": trace, "retrieval_ms": retrieval_ms,
                "total_ms": (perf_counter()-t)*1000, "prompt": prompt}
