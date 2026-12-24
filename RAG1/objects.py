from pydantic import  BaseModel , Field

class Answer(BaseModel):
    answer:str= Field(description="the is needed for the user question")
    context:str= Field(description="this is the context that the agent used to answer the user question")
