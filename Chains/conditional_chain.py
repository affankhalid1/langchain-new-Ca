from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain.schema.runnable import RunnableBranch, RunnableLambda
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import Literal
import os

load_dotenv()

string_parser = StrOutputParser()
api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model= "llama-3.3-70b-versatile", api_key=api_key)
class Sentiment(BaseModel):
    Sentiment:Literal["Positive", "Negative"] = Field(description="The sentiment of the feedback.")
parser = PydanticOutputParser(pydantic_object=Sentiment)

# llm_structured= llm.with_structured_output(Sentiment)

prompt1 = PromptTemplate(
    template="Classify the sentiment of the following feedback text into positive or negative \n feedback: {feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={"format_instructions":parser.get_format_instructions()}
)

prompt_2 = PromptTemplate(
    template="Write an appropriate response for this positive feedback \n feedback: {feedback}.",
    input_variables=["feedback"]
)
prompt_3 = PromptTemplate(
    template="Write an appropriate response for this negative feedback \n feedback: {feedback}.",
    input_variables=["feedback"]
)

classifier_chain = prompt1 | llm | parser
branch_chain = RunnableBranch(
    (lambda x:x.Sentiment== "Positive", prompt_2 | llm | string_parser),
    (lambda x:x.Sentiment == "Negative", prompt_3 | llm | string_parser),
    RunnableLambda(lambda x: "could not find sentiment.")
)
chain = classifier_chain | branch_chain
print(chain.invoke({"feedback":"This is a very humble place and the people are very kind, and gentle."}))
chain.get_graph().print_ascii()