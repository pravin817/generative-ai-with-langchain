from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=1024)

response = embedding_model.embed_query("The capital of India is New Delhi.")

print(response)