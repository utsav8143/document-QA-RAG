import time
import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from dotenv import load_dotenv

load_dotenv()

groq_api = os.getenv("GROQ_API_KEY")
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

st.title("GROQ Model Document Q&A")

llm = ChatGroq(api_key=groq_api, model="openai/gpt-oss-20b")

print(llm)

prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question.
    <context>
    {context}
    </context>
    Question:{input}
    """

)


def vector_embedding():
    if "vectors" not in st.session_state:
        st.session_state.embedding = GoogleGenerativeAIEmbeddings(
            model="gemini-embedding-001")
        st.session_state.loader = PyPDFDirectoryLoader("./us_census")
        st.session_state.docs = st.session_state.loader.load()
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200)
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(
            st.session_state.docs[:20])
        st.session_state.vectors = FAISS.from_documents(
            st.session_state.final_documents, st.session_state.embedding)


prompt1 = st.text_input("Enter your question from the documents.")

if st.button("Creating Vector Store"):
    vector_embedding()
    st.swrite("Vector Store DB Is Ready.")

response = None

if prompt1:
    if "vectors" not in st.session_state:
        st.warning("Please click document embedding first")
    else:
        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = st.session_state.vectors.as_retriever()
        retrieval_chain = create_retrieval_chain(retriever, document_chain)

        start = time.process_time()
        response = retrieval_chain.invoke({'input': prompt1})
        st.write(response['answer'])

if response:
    with st.expander("Documnet Similarity Search"):
        # Find relevant chunks
        for doc in response["context"]:
            st.write(doc.page_content)
            st.write("-----------------------")
