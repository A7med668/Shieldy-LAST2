## Assumption
I assume you have PDF documents related to mobile security placed in `data/raw_pdfs/` (relative to your working directory), and that you have the required Python environment with `llama-index` and its dependencies installed. The RAG index has not been built yet, so the following code builds it and then retrieves an answer for the difference between static and dynamic analysis.

## Code
```python
import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core import Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

# Configuration – adjust model/API key as needed
Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002")
Settings.llm = OpenAI(model="gpt-4o-mini")

data_dir = "data/raw_pdfs"
index_dir = "data/index"

if not os.path.exists(index_dir):
    print("Building index from PDFs...")
    documents = SimpleDirectoryReader(data_dir).load_data()
    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir=index_dir)
    print("Index built and saved.")
else:
    from llama_index.core import StorageContext, load_index_from_storage
    storage_context = StorageContext.from_defaults(persist_dir=index_dir)
    index = load_index_from_storage(storage_context)
    print("Loaded existing index.")

query_engine = index.as_query_engine()
response = query_engine.query(
    "Explain the difference between static analysis and dynamic analysis in mobile security."
)
print("\n--- Answer ---\n")
print(response)
```

## Usage
1. Save the script as `query_static_dynamic.py`.
2. Ensure your OpenAI API key is set as environment variable `OPENAI_API_KEY`.
3. Run:  
   `python query_static_dynamic.py`  
   This will build the index (if not already present) and output the explanation from your files.