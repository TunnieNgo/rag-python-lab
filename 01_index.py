from src.cli import parser, init
from src.display import show_docs

if __name__ == '__main__':
    lab = init(parser('Loading, Recursive Chunking, Embedding, ChromaDB', question=False).parse_args())
    print('Documents:', len(lab.documents), '| Chunks:', len(lab.chunks), '| Split ms:', lab.split_ms)
    show_docs(lab.chunks[:2], limit=800)
    row = lab.store.get(ids=[lab.chunks[0].metadata['chunk_id']], include=['embeddings'])
    print('Vector length:', len(row['embeddings'][0]), '| First 8:', row['embeddings'][0][:8])
