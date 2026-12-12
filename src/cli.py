import argparse
from pathlib import Path
from .config import *
from .utils import metadata_filter
from .display import show_answer


def parser(description, question=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--data', type=Path, default=DATA_PATH)
    p.add_argument('--db', type=Path, default=DB_PATH)
    p.add_argument('--size', type=int, default=CHUNK_SIZE)
    p.add_argument('--overlap', type=int, default=CHUNK_OVERLAP)
    p.add_argument('--skip-pages', type=int, default=SKIP_FIRST_PDF_PAGES)
    p.add_argument('--k', type=int, default=TOP_K)
    p.add_argument('--fetch-k', type=int, default=FETCH_K)
    p.add_argument('--mmr-lambda', type=float, default=MMR_LAMBDA)
    if question:
        p.add_argument('--question', '-q')
    return p


def init(args):
    if not (0 <= args.overlap < args.size and 0 < args.k <= args.fetch_k and 0 <= args.mmr_lambda <= 1 and args.skip_pages >= 0):
        raise ValueError('Kiểm tra size, overlap, k, fetch-k, mmr-lambda, skip-pages.')
    from .pipeline import Lab
    return Lab(args)


def add_retrieval_options(p):
    p.add_argument('--dense-mode', choices=['similarity','mmr'], default='similarity')
    p.add_argument('--threshold', type=float, default=None, help='Cosine threshold cho nhánh dense, mặc định tắt')
    p.add_argument('--source')
    p.add_argument('--page', type=int)
    p.add_argument('--section')


def options(args):
    if args.threshold is not None and not -1 <= args.threshold <= 1:
        raise ValueError('Threshold phải nằm trong [-1,1].')
    return dict(filt=metadata_filter(args.source, args.page, args.section),
                dense_mode=args.dense_mode, threshold=args.threshold)


def show_result(result):
    print('Trace:', result['trace'])
    print(f"Retrieval: {result['retrieval_ms']:.1f} ms | Total: {result['total_ms']:.1f} ms")
    if result['prompt'] == 'naive':
        print(result['answer'])
    else:
        show_answer(result['answer'], result['docs'])
