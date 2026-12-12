"""Pipeline tích hợp của notebook. Luôn dùng Recursive Chunking, không tạo Semantic index."""
from src.cli import parser, init, add_retrieval_options, options, show_result
from src.config import QUESTION


def ask_advanced(lab, question, **opt):
    # Chi tiết 4 bước để dễ giảng dạy. Lab luôn tạo index Recursive.
    from time import perf_counter
    start = perf_counter()
    # 1. Query Rewriting (giữ cả câu hỏi gốc).
    new_query = lab.rewrite(question)
    # 2. Dense + BM25 -> RRF; fusion hai truy vấn.
    ensemble = lab.make_hybrid(opt.get('filt'))
    pool = lab.rewritten_pool(question, new_query, ensemble, **opt)
    # 3. LLM Reranking theo câu hỏi gốc.
    docs = lab.rerank(question, pool)
    retrieval_ms = (perf_counter()-start)*1000
    # 4. Grounded Prompt + LLM + Citation [S1], [S2]...
    answer = lab.generate(question, docs, 'grounded')
    return dict(answer=answer, docs=docs, trace=dict(mode='advanced', rewritten_query=new_query,
        candidates=len(pool)), retrieval_ms=retrieval_ms, total_ms=(perf_counter()-start)*1000, prompt='grounded')


if __name__ == '__main__':
    p = parser(__doc__)
    p.add_argument('--mode', choices=['all','naive','cited','grounded','advanced'], default='advanced')
    add_retrieval_options(p); args = p.parse_args(); opt = options(args)
    lab = init(args); q = args.question or QUESTION
    print('Question:', q)
    modes = ['naive','grounded','advanced'] if args.mode == 'all' else [args.mode]
    for mode in modes:
        print('\n===', mode, '===')
        result = ask_advanced(lab, q, **opt) if mode == 'advanced' else lab.ask(q, mode, **opt)
        show_result(result)
