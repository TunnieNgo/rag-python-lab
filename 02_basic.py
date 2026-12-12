from src.cli import parser, init
from src.config import QUESTION
from src.display import show_docs, show_answer

if __name__ == '__main__':
    p = parser('Baseline ngắn và Citation; cùng context')
    p.add_argument('--include-no-rag', action='store_true')
    args = p.parse_args(); lab = init(args); q = args.question or QUESTION
    docs = lab.store.similarity_search(q, k=lab.k)
    show_docs(docs)
    if args.include_no_rag:
        print('LLM without RAG:', lab.llm.invoke(q).content)
    print('Naive:', lab.generate(q, docs, 'naive'))
    print('Naive + citations:')
    show_answer(lab.generate(q, docs, 'cited'), docs)
