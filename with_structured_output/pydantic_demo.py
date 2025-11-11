from pydantic import BaseModel, EmailStr, Field


class Student(BaseModel):
    name:str = "Shahid"
    age:int = None
    email:EmailStr
    cgpa:float = Field(gt=1, lt=10, default=7, description="A decimal value representing the cgpa of the student")

new_student = {"age":"34","email":"abc21@gmail.com"}
student = Student(**new_student)
print(student)
student_dict = student.model_dump()
print(student_dict)
student_json = student.model_dump_json()
print(student_json)