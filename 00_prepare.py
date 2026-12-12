from src.cli import parser, init
from importlib.metadata import version
from pathlib import Path
import json

if __name__ == '__main__':
    p = parser('Chuẩn bị index và kiểm tra API', question=False)
    p.add_argument('--index-only', action='store_true')
    args = p.parse_args()
    lab = init(args)
    print(lab.info)
    if not args.index_only:
        print('Embedding dimension:', len(lab.embeddings.embed_query('Kiểm tra kết nối')))
        print('LLM:', lab.llm.invoke('Chỉ trả lời OK.').content)
    packages = ['langchain-core','langchain-openai','langchain-chroma','langchain-community','langchain-classic','langchain-text-splitters','chromadb','pypdf']
    Path('artifacts').mkdir(exist_ok=True)
    Path('artifacts/versions.json').write_text(json.dumps({p:version(p) for p in packages}, indent=2))
