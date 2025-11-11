from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.schema.runnable import RunnableParallel
from pydantic import BaseModel, Field
from typing import Optional
import os

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model= "llama-3.3-70b-versatile", api_key=api_key)


class Notes(BaseModel):
    Introduction:str = Field(description="Introduction According to text.")
    Advantages:Optional[list[str]] = Field("Advantages According to the text")
    Disadvantages:Optional[list[str]] = Field("DisAdvantages According to the text")
    Keypoints:Optional[list[str]] = Field("Keypoints According to the text")


class Short_questions(BaseModel):
    short_questions: dict[str, str]
    
class Merged_Answer(Notes, Short_questions):
    pass

prompt1 = PromptTemplate(
    template="Generate short and simple notes and it should also contain at least 5 key points from the following text \n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Genrate 5 question-answer pairs in dictionary format from the following text \n {text}.",
    input_variables=["text"]
)
prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz.\n Quiz {quiz} \n and \n Notes {notes}.",
    input_variables=["quiz", "notes"]
)

parser = StrOutputParser()
notes_structured_llm = llm.with_structured_output(Notes)
short_answers_llm = llm.with_structured_output(Short_questions)
merge_answer_llm = llm.with_structured_output(Merged_Answer)
parallel_chain = RunnableParallel(
    {
        "notes": prompt1 |notes_structured_llm ,
        "quiz": prompt2 | short_answers_llm 
    }
)
merging_chain = prompt3 | merge_answer_llm 
chain = parallel_chain | merging_chain


text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.

"""
result = chain.invoke({"text": text})

print(result)
chain.get_graph().print_ascii()