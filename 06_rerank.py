from src.cli import parser, init, add_retrieval_options, options
from src.config import QUESTION
from src.display import show_docs

if __name__ == '__main__':
    p = parser('LLM reranker structured output, cùng pool trước/sau')
    add_retrieval_options(p); args = p.parse_args(); opt = options(args)
    lab = init(args); q = args.question or QUESTION
    ensemble = lab.make_hybrid(opt['filt'])
    pool = lab.hybrid_search(q, ensemble, **opt)[:lab.fetch_k]
    print('Before:', len(pool)); show_docs(pool[:lab.k])
    print('After:'); show_docs(lab.rerank(q, pool))
