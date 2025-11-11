import os
import streamlit as st
from dotenv import load_dotenv
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
import torch

# Load .env variables
load_dotenv()

# Set LangSmith (Tracing) keys
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = "hf-context-qa-app"  # Optional custom project name

# Streamlit UI
st.title("🧠 Hugging Face + LangChain + LangSmith Q&A Bot")

question = st.text_input("❓ Enter your question", "Can you summarize the speech?")
context = st.text_area("📄 Paste your context", height=300)


# Load Hugging Face model
hf_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", max_length=256)
llm = HuggingFacePipeline(pipeline=hf_pipeline)

# LangChain Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please respond to the user request only based on the given context."),
    ("user", "Question: {question}\nContext: {context}")
])

# Output parser
output_parser = StrOutputParser()

# LangChain chain
chain = prompt | llm | output_parser

# Run on button click
if st.button("Generate Response"):
    with st.spinner("🔄 Thinking..."):
        config = RunnableConfig(tags=["streamlit", "hf", "langsmith"])
        response = chain.invoke({"question": question, "context": context}, config=config)
        st.subheader("📝 Response:")
        st.write(response)
