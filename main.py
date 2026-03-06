import os
import json
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from ddgs import DDGS
import time
# Load environment variables
load_dotenv()

app = FastAPI(title="Valid Person Finder API")
app.mount("/static", StaticFiles(directory="static"), name="static")

class SearchRequest(BaseModel):
    company: str
    designation: str

# 1. TOKEN OPTIMIZED TOOL
class WebSearchTool(BaseTool):
    name: str = "web_search"
    description: str = "Searches web for people. Very strict token limits."

    def _run(self, query: str) -> str:
        time.sleep(2) 
        try:
            with DDGS() as ddgs:
                # region='wt-wt' forces global English results, bypassing localized blocks
                results = list(ddgs.text(query, region='wt-wt', safesearch='off', max_results=2))
                if not results:
                    return "No results."
                
                clean_output = ""
                for r in results:
                    body = str(r.get('body', ''))[:150]
                    clean_output += f"URL: {r.get('href')}\nSnippet: {body}...\n\n"
                
                return clean_output.strip()
        except Exception:
            return "Search failed."

web_search = WebSearchTool()
class PersonResult(BaseModel):
    first_name: str | None = None
    last_name: str | None = None
    current_title: str | None = None
    source_url: str | None = None
    confidence_score: float = 0.0


llm = LLM(
    model="groq/llama-3.1-8b-instant", #6000 token context window
    # model="groq/mixtral-8x7b-32768", 
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)
def limit_rate(step_output):
    print("--- Sleeping to prevent Groq Rate Limit ---")
    time.sleep(15) # 15 seconds is usually enough to clear the 6k TPM bucket
    
def run_crewai_pipeline(company: str, designation: str):
    query_generator = Agent(
        role="Search Query Generator",
        goal=f"Generate effective search queries to find the {designation} at {company}.",
        backstory=(
            "You specialize in generating search engine queries for OSINT research. "
            "You create short and precise queries that help locate people on LinkedIn, "
            "Wikipedia, and company websites."
        ),
        verbose=True,
        llm=llm
    )
    # Agent 1: Researcher (Stays the same, focused on finding data)
    researcher = Agent(
        role="OSINT Researcher",
        goal="Search the web and collect candidate names.",
        backstory=(
            "You execute search queries and extract possible names of people "
            "associated with the company and role."
        ),
        verbose=True,
        tools=[web_search],
        llm=llm
    )

    extractor = Agent(
        role="Evidence Extractor",
        goal="Extract structured evidence linking a person to the role and company.",
        backstory=(
            "You analyze search results and identify evidence that confirms "
            "a person works at the company with the given title."
        ),
        verbose=True,
        llm=llm
    )
    # Agent 2: Validator (Stays the same, cross-references sources)
    validator = Agent(
        role="Data Validator",
        goal="Verify that the extracted name is a real person holding the role.",
        backstory=(
            "You check if the extracted name is a real human name and matches the company and title."
        ),
        verbose=True,
        llm=llm
    )

    # Agent 3: Reporter (The "Guardrail" Agent)
    reporter = Agent(
        role="Formatter",
        goal="Convert validated data into the required structure.",
        backstory="You only format data. You never invent names.",
        verbose=True,
        llm=llm
    )

    # TASKS
    query_task = Task(
        description=(
            f"Generate 4 search queries to find the {designation} at {company}.\n\n"
            "Queries should target:\n"
            "- LinkedIn\n"
            "- Company websites\n"
            "- Wikipedia\n\n"
            "Example format:\n"
            "1. company designation\n"
            "2. who is the designation of company\n"
            "3. site:linkedin.com company designation\n"
            "4. \"company\" designation"
        ),
        expected_output="A numbered list of 4 search queries.",
        agent=query_generator
    )
    research_task = Task(
        description=(
            "Use the generated queries to search the web.\n\n"
            "Steps:\n"
            "1. Execute each query using web_search.\n"
            "2. Extract possible human names.\n"
            "3. Keep the source URL.\n"
            "4. Ignore usernames or single names.\n\n"
            "Return all candidate names you find."
        ),
        # expected_output="List of candidate names with titles and source URLs.",
        expected_output="A PersonResult object with either the found data or null values if no one was found.",
        agent=researcher,
        context=[query_task]
    )

    extract_task = Task(
        description=(
            "From the researcher results:\n"
            "1. Identify the most likely candidate.\n"
            "2. Extract their full name.\n"
            "3. Confirm company and role from the snippet.\n"
            "4. Provide the supporting text snippet.\n\n"
            "If evidence is weak, return NOT FOUND."
        ),
        expected_output="Name, Title, Company, Source URL, Evidence snippet.",
        agent=extractor,
        context=[research_task]
    )
    validate_task = Task(
        description=(
            "Validate the extracted person.\n\n"
            "Rules:\n"
            "- Name must be 'First Last'.\n"
            "- Evidence must mention both company and role.\n"
            "- Reject nicknames or usernames.\n\n"
            "Output:\n"
            "Verified Name\n"
            "Company\n"
            "Title\n"
            "Source\n"
            "Confidence"
        ),
        expected_output="Verified name with confidence score.",
        agent=validator,
        context=[extract_task]
    )

    # THE MAGIC FIX: Force Pydantic output here
    report_task = Task(
        description=(
            "Map the validated result into the PersonResult schema.\n"
            "Split first and last names.\n"
            "If NOT FOUND return null values."
        ),
        expected_output="PersonResult structured output",
        agent=reporter,
        context=[validate_task],
        output_pydantic=PersonResult
    )

    crew = Crew(
        agents=[
            query_generator,
            researcher,
            extractor,
            validator,
            reporter
        ],
        tasks=[
            query_task,
            research_task,
            extract_task,
            validate_task,
            report_task
        ],
        process=Process.sequential,
        step_callback=limit_rate, #to avoid Groq rate limits
        verbose=True
    )

    result = crew.kickoff()
    
    # Access the structured data directly
    return result.pydantic.model_dump_json()


@app.post("/api/search")
async def search_person(req: SearchRequest):
    try:
        raw_result = run_crewai_pipeline(req.company, req.designation)
        cleaned_result = str(raw_result).replace("```json", "").replace("```", "").strip()
        parsed_json = json.loads(cleaned_result)
        return parsed_json
    except json.JSONDecodeError:
        return {
            "first_name": None,
            "last_name": None,
            "current_title": req.designation,
            "source_url": None,
            "confidence_score": 0.0,
            "error": "Failed to parse structured response from Agent."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))