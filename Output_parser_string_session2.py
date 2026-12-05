
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ------------------------------------------------
# 1. SELECT THE MODEL
# ------------------------------------------------

MODEL_PROVIDER = "Gemini"  # Change to "Ollama" when needed
if MODEL_PROVIDER == "Gemini":
    model = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.3
    )

elif MODEL_PROVIDER == "Ollama":
    model = ChatOllama(
        model="qwen2.5:3b",
        temperature=0.2
    )

else:
    raise ValueError("MODEL_PROVIDER must be 'Gemini' or 'Ollama'")

# ------------------------------------------------
# 2. CREATE THE STRING OUTPUT PARSER
# ------------------------------------------------

parser = StrOutputParser()

# ------------------------------------------------
# 3. CREATE THE PROMPT TEMPLATE
# ------------------------------------------------

prompt = PromptTemplate(
    input_variables=["Destination", "Days", "Travel_Style"],
    template="""
    You are a creative travel planner.

    Create a simple travel plan using these details:

    Destination: {Destination}
    Number of days: {Days}
    Travel style: {Travel_Style}

    Include:
    1. A trip title
    2. A daily itinerary with morning, afternoon,
       evening and night activities
    3. One budget tip

    Present the answer in a clear, readable format.
    """
)

# ------------------------------------------------
# 4. CONNECT THE PIPELINE
# ------------------------------------------------

chain = prompt | model | parser

# ------------------------------------------------
# 5. TAKE DYNAMIC USER INPUTS
# ------------------------------------------------

Destination = input("Enter your favorite destination: ")
Days = int(input("Enter the number of days you wish to stay: "))
Travel_Style = input(
    "Enter travel style (Economy / Business / Luxury): "
)

# ------------------------------------------------
# 6. INVOKE THE CHAIN
# ------------------------------------------------

results = chain.invoke({
    "Destination": Destination,
    "Days": Days,
    "Travel_Style": Travel_Style
})

# ------------------------------------------------
# 7. DISPLAY THE RESULT
# ------------------------------------------------

print("\n--- YOUR TRAVEL PLAN ---")
print(results)

print("\n--- RESULT TYPE ---")
print(type(results))
