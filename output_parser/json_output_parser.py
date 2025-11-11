from langchain_groq import ChatGroq
from langchain_huggingface import  ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()

# api_key = os.getenv("GROQ_API_KEY")

# llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(llm = llm)

parser = JsonOutputParser()

template1 = PromptTemplate(
    template="Give me the name, age and city of a fictional person \n {format_instruction}",
    input_variables=[],
    partial_variables={"format_instruction":parser.get_format_instructions()}
)
chain = template1 | model | parser

result = chain.invoke({})
print(result)

