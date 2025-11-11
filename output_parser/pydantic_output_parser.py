from langchain_groq import ChatGroq
from langchain_huggingface import  ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

# api_key = os.getenv("GROQ_API_KEY")

# llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

llm = HuggingFaceEndpoint(
    repo_id="google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(llm = llm)

class Person(BaseModel):
    name:str = Field(description="Name of the person")
    age:int = Field(gt=18, description="Age of the person.")
    city:str = Field(description="Name of the city the person belongs to.")
    country:str = Field(description="Name of the country the person belongs to.")

parser = PydanticOutputParser(pydantic_object=Person)


template = PromptTemplate(
    template="Generate the name, age , city , country of {place} person \n {format_instruction}",
    input_variables=["place"],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

# prompt = template.format(place="Karachi")
# print(prompt)

chain = template | model | parser

result = chain.invoke({"place":"chakwal"})
print(result)