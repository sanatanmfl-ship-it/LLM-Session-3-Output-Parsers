from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
# Updated imports for Structured Output Parser
## Important for Structured Output Parser
from langchain_classic.output_parsers import (
    StructuredOutputParser,
    ResponseSchema
)

from langchain_core.prompts import PromptTemplate


# ------------------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# ------------------------------------------------


load_dotenv()

# ------------------------------------------------
# 2. SELECT THE MODEL
# ------------------------------------------------

Model_Provider="Ollama"  ## Change to Ollama when needed


if Model_Provider=="Gemini":
    model=ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.2
    )

elif Model_Provider=="Ollama":
    model=ChatOllama(
        model="qwen2.5:3b",
        temperature=0.3
    )

else:
    raise ValueError("Model Provider should not be empty")


# ------------------------------------------------
# 3. DEFINE THE RESPONSE SCHEMA  (This is the work required before making Structured Output
# object, schema should be set)
# ------------------------------------------------

response_schemas=[
    ResponseSchema(
        name="trip title",
        description=" A creative title for the plan"
    ),
    ResponseSchema(
        name="Destination",
        description=" Destination entered by the user."
    ),
    ResponseSchema(
        name="Days",
        description="No of Days user will be spenting on the trip"
    ),
    ResponseSchema(
        name="Travel Style",
        description="What will be the style of Travel (i.e. Economy, Business, Luxury)?"
            
    ),
    ResponseSchema(
        name="Itenerary",
        description="A list of daily itinerary objects." 
        "Each object must contain day, morning, afternoon, evening and night."
        "Each activity must belong to its correct time slot."
                
    ),
    ResponseSchema(
        name="Budget Trip",
        description="A practical tip for managing travel expenses "
                    
    )
]
# ------------------------------------------------
# Now as we have predefined schema i.e.response_schemas , we can create 
# Structured Output Parser
# 4. CREATE THE STRUCTURED OUTPUT PARSER
# ------------------------------------------------

parser=StructuredOutputParser.from_response_schemas(response_schemas)


# ------------------------------------------------
# 5.Create Prompt Template
# ------------------------------------------------

prompt=PromptTemplate(
    input_variables=[
        "Destination",
        "Days",
        "Travel_style"
    ],
    template="""
    Create a travel plan basically:
    
    Destination:{Destination},
    Days:{Days},
    Travel Style:{Travel_style}
    
    Follow these rules:
    1. Create exactly the requested number of days.
    2. Include morning, afternoon, evening and night activities.
    3. Keep each activity in its correct time slot.
    4. Avoid unnecessary repetition of attractions.
    5. Match activities to the selected travel style.
    6. Return the specified fields in the required format.
    7. Do not include explanations outside the structured output.
    {format_instructions}
    """,
    
    partial_variables={
        "format_instructions":parser.get_format_instructions()
    }
)
# partial_variables automatically inserts the parser's
# formatting instructions into the prompt.


# ------------------------------------------------
# 6. Connecting the Entire workflow
# ------------------------------------------------

chain=prompt | model | parser


# ------------------------------------------------
# 7. TAKE DYNAMIC USER INPUTS
# ------------------------------------------------

Destination = input(
    "Enter your favorite travel destination: "
)

Days = int(
    input("Enter the number of days you wish to stay: ")
)

Travel_Style = input(
    "Enter your travel style (Economy / Business / Luxury): "
)

# ------------------------------------------------
# 8. Invoking the entire chain
# ------------------------------------------------

results=chain.invoke(
    {
        "Destination":Destination,
        "Days":Days,
        "Travel_style":Travel_Style
    }
)

# ------------------------------------------------
# 9. DISPLAY THE COMPLETE RESULT
# ------------------------------------------------

print("\n--- YOUR TRAVEL PLAN ---")
print(results)

print("\n--- RESULT TYPE ---")
print(type(results))
