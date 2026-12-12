from src.cli import parser, init, show_result
from src.config import QUESTION, SEMANTIC_PERCENTILE, SEMANTIC_BUFFER
from src.display import show_docs
from statistics import mean
import pandas as pd

if __name__ == '__main__':
    p = parser('Recursive vs Semantic Chunking — cùng model, K, prompt')
    p.add_argument('--percentile', type=float, default=SEMANTIC_PERCENTILE)
    p.add_argument('--buffer', type=int, default=SEMANTIC_BUFFER)
    p.add_argument('--retrieval-only', action='store_true')
    args = p.parse_args()
    if not 0 <= args.percentile <= 100 or args.buffer < 0:
        p.error('percentile 0..100, buffer >=0')
    lab = init(args); q = args.question or QUESTION
    lab.build_semantic(args.percentile, args.buffer)
    rows = []
    for name, chunks, split_ms, mode in [('Recursive', lab.chunks, lab.split_ms, 'naive'),
        ('Semantic', lab.semantic_chunks, lab.semantic_split_ms, 'semantic')]:
        lengths = [len(d.page_content) for d in chunks]
        row = dict(method=name, chunks=len(chunks), min_chars=min(lengths), avg_chars=round(mean(lengths),1),
                   max_chars=max(lengths), split_ms=round(split_ms,1))
        print('\n===', name, '===')
        if args.retrieval_only:
            from time import perf_counter
            t = perf_counter(); docs, _ = lab.retrieve(q, mode)
            row['retrieval_ms'] = round((perf_counter()-t)*1000,1)
        else:
            result = lab.ask(q, mode); docs = result['docs']; show_result(result)
            row.update(retrieval_ms=round(result['retrieval_ms'],1), total_ms=round(result['total_ms'],1))
        show_docs(docs, limit=250)
        row.update(retrieved=len(docs), context_chars=len('\n\n'.join(d.page_content for d in docs)))
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
