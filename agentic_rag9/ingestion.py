from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import WebBaseLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

load_dotenv()


urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

docs = [WebBaseLoader(url).load() for url in urls]
docs_list = [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=250, chunk_overlap=0
)
doc_splits = text_splitter.split_documents(docs_list)

embeddings = GoogleGenerativeAIEmbeddings( model="gemini-embedding-2", google_api_key=os.environ["GOOGLE_API_KEY"],task_type="retrieval_document")

# PineconeVectorStore.from_documents(
#         doc_splits, embeddings, index_name=os.environ["INDEX_NAME"]
#     )

retriever = PineconeVectorStore(embeddings, index_name=os.environ["INDEX_NAME"]).as_retriever()