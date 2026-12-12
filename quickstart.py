"""RAG tối giản, có citation — baseline Recursive + ChromaDB."""
from src.cli import parser, init, show_result
from src.config import QUESTION

if __name__ == '__main__':
    args = parser(__doc__).parse_args(); lab = init(args)
    show_result(lab.ask(args.question or QUESTION, 'grounded'))
