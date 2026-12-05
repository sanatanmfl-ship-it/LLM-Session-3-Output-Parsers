
from dotenv import load_dotenv  # Loads API keys from .env
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

# Step 1: Load environment variables (required for Gemini API)
load_dotenv()

# ------------------------------------------------
# 1. SELECT THE MODEL
# ------------------------------------------------

MODEL_PROVIDER = "Gemini"  # Change to "Gemini" when needed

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
# 2. CREATE THE JSON OUTPUT PARSER
# ------------------------------------------------

parser = JsonOutputParser()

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

    Return the following fields in JSON:
    trip_title, destination, total_days, travel_style,
    itinerary, budget_tip.

    The itinerary must contain one object for each day.
    Each object must contain:
    day, morning, afternoon, evening, night.

    Make the travel plan practical and beginner-friendly.

    {format_instructions}
    """,

    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
    # partial_variables automatically inserts the parser's
    # formatting instructions into the prompt.
)

# ------------------------------------------------
# 4. CONNECT THE PIPELINE
# ------------------------------------------------

chain = prompt | model | parser

# ------------------------------------------------
# 5. TAKE DYNAMIC USER INPUTS
# ------------------------------------------------

Destination = input(
    "Enter your favorite travel destination: "
)

Days = int(
    input("Enter the number of days you wish to travel: ")
)

Travel_Style = input(
    "Enter your travel style (Economy / Business / Luxury): "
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
# 7. DISPLAY THE COMPLETE RESULT
# ------------------------------------------------

print("\n--- YOUR TRAVEL PLAN ---")
print(results)

print("\n--- RESULT TYPE ---")
print(type(results))

# ------------------------------------------------
# 8. ACCESS INDIVIDUAL JSON FIELDS
# ------------------------------------------------

print("\n--- TRAVEL PLAN DETAILS ---")

print("Trip Title:", results["trip_title"])
print("Destination:", results["destination"])
print("Total Days:", results["total_days"])
print("Travel Style:", results["travel_style"])
print("Budget Tip:", results["budget_tip"])

# ------------------------------------------------
# 9. DISPLAY THE DAILY ITINERARY
# ------------------------------------------------

print("\n--- DAILY ITINERARY ---")

for day_plan in results["itinerary"]:
    print(f"\nDay {day_plan['day']}")
    print("Morning:", day_plan["morning"])
    print("Afternoon:", day_plan["afternoon"])
    print("Evening:", day_plan["evening"])
    print("Night:", day_plan["night"])
