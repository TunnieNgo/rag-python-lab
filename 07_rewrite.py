from src.cli import parser, init, add_retrieval_options, options
from src.config import QUESTION
from src.display import show_docs

if __name__ == '__main__':
    p = parser('Query Rewriting: original + rewritten, RRF')
    add_retrieval_options(p); args = p.parse_args(); opt = options(args)
    lab = init(args); q = args.question or QUESTION
    new = lab.rewrite(q); print('Original:', q, '\nRewritten:', new)
    ensemble = lab.make_hybrid(opt['filt'])
    print('Original hybrid:'); show_docs(lab.hybrid_search(q, ensemble, **opt)[:lab.k])
    print('Fused:'); show_docs(lab.rewritten_pool(q, new, ensemble, **opt)[:lab.k])
