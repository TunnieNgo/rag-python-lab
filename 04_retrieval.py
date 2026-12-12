from src.cli import parser, init, add_retrieval_options, options
from src.config import QUESTION, SIMILARITY_THRESHOLD
from src.display import show_docs
from src.utils import metadata_filter

if __name__ == '__main__':
    p = parser('Top-K, cosine threshold, MMR, metadata filtering')
    add_retrieval_options(p)
    args = p.parse_args(); opt = options(args); lab = init(args); q = args.question or QUESTION
    scored = lab.scored(q)
    for i, (d, dist) in enumerate(scored, 1):
        print(f'{i}: distance={dist:.4f} | similarity={1-float(dist):.4f} | {d.page_content[:100]}')
    print('Top-1:'); show_docs([d for d, _ in scored[:1]])
    threshold = SIMILARITY_THRESHOLD if args.threshold is None else args.threshold
    print('Threshold:', threshold); show_docs([d for d, dist in scored if 1-float(dist) >= threshold])
    print('MMR:'); show_docs(lab.dense(q, mode='mmr'))
    filt = opt['filt']
    if filt is None and scored:
        m = scored[0][0].metadata
        filt = metadata_filter(m['source'], m['page_number'] or None)
        print('Filter minh họa lấy từ top-1, không phải tự xác định phạm vi nghiệp vụ.')
    if filt:
        print('Metadata:', filt); show_docs(lab.dense(q, filt=filt, mode=args.dense_mode))
