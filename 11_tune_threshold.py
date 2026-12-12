from src.cli import parser, init
import pandas as pd
from math import inf


def scores(lab, rows, source):
    return [(bool(units), max((1-float(dist) for _,dist in lab.scored(q, filt={'source':source})),default=-inf))
            for _,q,_,units in rows]


def assess(rows, threshold):
    fp=sum(not scope and score>=threshold for scope,score in rows)
    fn=sum(scope and score<threshold for scope,score in rows)
    return dict(threshold=threshold,FP=fp,FN=fn,cost=2*fp+fn)

if __name__=='__main__':
    from src.evaluation import load_gold
    p=parser('Tune cosine gate trên dev, báo cáo held-out test',question=False)
    p.add_argument('--eval-source'); p.add_argument('--gold-file')
    args=p.parse_args(); lab=init(args)
    dev,source=load_gold(lab,'dev',args.eval_source,args.gold_file)
    test,_=load_gold(lab,'test',source,args.gold_file)
    dev_scores=scores(lab,dev,source)
    ranked=sorted((assess(dev_scores,i/100) for i in range(-100,101)),key=lambda r:(r['cost'],r['FN'],r['threshold']))
    print(pd.DataFrame(ranked[:5]).to_string(index=False))
    print('Held-out test:',assess(scores(lab,test,source),ranked[0]['threshold']))
    print('Gate đánh giá có/không có dữ liệu theo cosine, không phải accuracy câu trả lời.')
