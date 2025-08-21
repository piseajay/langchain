from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
import getpass, os
from third_parties.linkedin import scrape_linkedin_profile

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter API key for OpenAI: ")

cricket_prompt_template = """
        Given the information {information} about a Cricket player, I want you to :
        1. Guess the Cricketer Name
        2. Provide a short summary about that cricketer in 3-4 lines.
"""

linkedin_prompt_template = """
        Given the information {information} about a person, I want you to :
        1. Create a short summary
        2. Two interesting facts about them.
"""

summary_prompt_template = PromptTemplate(
    input_variables=["information"], template=linkedin_prompt_template
)

openai_llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")
ollama_llm = ChatOllama(temperature=0, model="llama3.2")

chain = summary_prompt_template | openai_llm | StrOutputParser()

#information = "His highest ODI score is 183, and it is against Pakistan"
linkedin_data = scrape_linkedin_profile(linkedin_profile_url="https://www.linkedin.com/in/eden-marco/", mock=True)

result = chain.invoke(input={"information": linkedin_data})

print(result)
