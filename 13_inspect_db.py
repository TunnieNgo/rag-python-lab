from src.cli import parser, init

if __name__ == '__main__':
    lab = init(parser('Inspect ChromaDB', question=False).parse_args())
    row = lab.store.get(limit=1, include=['documents','metadatas','embeddings'])
    print(lab.info)
    print(row['ids'], row['metadatas'], row['documents'])
    print('Stored vector length:', len(row['embeddings'][0]))
