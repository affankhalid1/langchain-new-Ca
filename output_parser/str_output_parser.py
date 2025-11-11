from langchain_groq import ChatGroq
from langchain_huggingface import  ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# api_key = os.getenv("GROQ_API_KEY")

# llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(llm = llm)

# detailed report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

# summary
template2 = PromptTemplate(
    template="Write a 5 line summary on the following text.\n {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser
result = chain.invoke({"topic":"Black hole"})
print(result)