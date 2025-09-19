from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langserve import add_routes
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
groq_api_key = os.getenv('GROQ_API_KEY')

# Setup chain
llm = ChatGroq(model='gemma2-9b-it', api_key=groq_api_key)
parser = StrOutputParser()

prompt = ChatPromptTemplate.from_messages([
    ('system', "Translate the following into {language}"),
    ('user', '{text}')
])

chain = prompt | llm | parser

# FastAPI app with OpenAPI disabled
app = FastAPI(
    title="Translation API",
    version='1.0',
    description='Translation service using LangChain and Groq',
    # docs_url=None,      # Disable Swagger UI
    redoc_url=None,     # Disable ReDoc
    # openapi_url=None    # Disable OpenAPI schema
)

add_routes(app, chain, path="/chain")

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)