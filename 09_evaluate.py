from src.cli import parser, init

if __name__ == '__main__':
    from src.evaluation import add_eval_options, benchmark
    p = parser('Benchmark retrieval: Hit@K, MRR@K, Coverage, Latency', question=False)
    add_eval_options(p); p.add_argument('--include-llm', action='store_true')
    p.add_argument('--skip-semantic', action='store_true')
    args = p.parse_args(); lab = init(args)
    table, path = benchmark(lab, args)
    print(table.to_string(index=False)); print('Artifacts:',path)
