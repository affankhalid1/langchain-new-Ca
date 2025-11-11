from typing import TypedDict

class Person(TypedDict):
    name : str
    age: int

new_peson : Person = {"name":"ALina", "age":7}
print(new_peson)