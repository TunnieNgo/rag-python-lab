from src.cli import parser, init, add_retrieval_options, options, show_result

if __name__ == '__main__':
    p = parser('Hỏi đáp terminal, không lưu lịch sử hội thoại')
    p.add_argument('--mode', choices=['naive','cited','grounded','advanced'], default='advanced')
    add_retrieval_options(p); args = p.parse_args(); opt = options(args); lab = init(args)
    while True:
        try:
            q = (args.question or input('Câu hỏi (exit để thoát): ')).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.casefold() in {'exit','quit','thoát'}: break
        if q: show_result(lab.ask(q, args.mode, **opt))
        if args.question is not None: break
