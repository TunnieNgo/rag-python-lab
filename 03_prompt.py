from src.cli import parser, init
from src.config import OUTSIDE_QUESTION
from src.display import show_answer

if __name__ == '__main__':
    args = parser('Basic vs Grounded: cùng question, context, LLM').parse_args()
    lab = init(args); q = args.question or OUTSIDE_QUESTION
    docs = lab.store.similarity_search(q, k=lab.k)
    print('Question:', q)
    print('Basic:', lab.generate(q, docs, 'naive', with_ids=True))
    print('Grounded:')
    show_answer(lab.generate(q, docs, 'grounded', with_ids=True), docs)
