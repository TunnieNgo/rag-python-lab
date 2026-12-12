from src.cli import parser, init, add_retrieval_options, options
from src.config import SEARCH_QUESTION
from src.display import show_docs

if __name__ == '__main__':
    p = parser('Dense, BM25 và Hybrid RRF')
    add_retrieval_options(p); args = p.parse_args(); opt = options(args)
    lab = init(args); q = args.question or SEARCH_QUESTION
    for mode in ['dense', 'bm25', 'hybrid']:
        print('\n===', mode, '===')
        docs, _ = lab.retrieve(q, mode, **opt); show_docs(docs)
