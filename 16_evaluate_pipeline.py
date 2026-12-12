from src.cli import parser, init

if __name__ == '__main__':
    from src.evaluation import add_eval_options, benchmark
    p = parser('Benchmark generation: recursive, semantic, grounded, advanced',question=False)
    add_eval_options(p); p.set_defaults(limit=2)
    p.add_argument('--judge',action='store_true',help='LLM-as-a-judge (tốn thêm API)')
    p.add_argument('--skip-semantic',action='store_true')
    args = p.parse_args(); lab = init(args)
    table,path = benchmark(lab,args,generation=True)
    print(table.to_string(index=False)); print('CSV và evidence JSON:',path)
