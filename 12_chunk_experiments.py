from src.cli import parser, init
from copy import copy
from statistics import mean
from src.utils import retrieval_metrics
import pandas as pd

if __name__=='__main__':
    from src.evaluation import load_gold
    p=parser('Thử các kích thước Recursive Chunking trên dev',question=False)
    p.add_argument('--sizes',type=int,nargs='+',default=[400,800])
    p.add_argument('--eval-source'); p.add_argument('--gold-file')
    args=p.parse_args(); results=[]
    for size in args.sizes:
        current=copy(args); current.size=size
        lab=init(current); gold,source=load_gold(lab,'dev',args.eval_source,args.gold_file)
        scores=[]
        for _,q,_,units in gold:
            if units:
                docs,_=lab.retrieve(q,'dense'); scores.append(retrieval_metrics(docs,units,source))
        if not scores: raise ValueError('Dev cần ít nhất một câu có evidence.')
        results.append(dict(size=size,overlap=args.overlap,k=lab.k,chunks=len(lab.chunks),embedded_now=lab.info['embedded_now'],
            **{metric:mean(row[metric] for row in scores) for metric in ['Hit@K','MRR@K','Coverage']}))
    print(pd.DataFrame(results).to_string(index=False))
