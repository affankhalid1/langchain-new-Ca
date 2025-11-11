from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """
class Person:
    def __init__(self, name, age):
        self.name = name
        self.age = age

    # Regular method
    def check_voting_eligibility(self):
        if self.age >= 18:
            return f"{self.name} is eligible to vote."
        else:
            return f"{self.name} is not eligible to vote."

# Create person objects
person1 = Person("Affan", 20)
person2 = Person("Ali", 16)

# Call the method
print(person1.check_voting_eligibility())  # Output: Affan is eligible to vote.
print(person2.check_voting_eligibility())  # Output: Ali is not eligible to vote.

"""


text_splitter = RecursiveCharacterTextSplitter.from_language(
    language= Language.PYTHON,
    chunk_size= 400,
    chunk_overlap =0
)

result = text_splitter.split_text(text)

print(result[1])