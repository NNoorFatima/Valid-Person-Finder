# Valid Person Finder API 

An autonomous OSINT (Open Source Intelligence) tool built with **FastAPI** and **CrewAI** that discovers the exact names of corporate executives based on a company name and designation. 

This project simulates an intelligence-gathering pipeline using a sophisticated multi-agent framework to construct queries, scrape public data, cross-validate evidence, and format the output into clean JSON.

## Key features 

* **Multi-Agent Framework:** Utilizes a 5-agent CrewAI pipeline (Query Generator, Researcher, Extractor, Validator, and Reporter) to ensure high-accuracy data retrieval.
* **Smart Query Construction:** Auto-generates targeted query variations (e.g., LinkedIn, Wikipedia, Official Websites) to bypass search engine limitations.
* **Automated Cross-Validation:** The `Validator` agent explicitly cross-references extracted snippets to ensure the person actively holds the queried role before assigning a confidence score.
* **Token & Rate-Limit Optimized:** Implements custom delays and HTML-backend parsing via DuckDuckGo to prevent shadow-banning and optimize LLM token usage.
* **Graceful Degradation:** Capable of recognizing weak evidence or missing data, outputting strict `null` values and a `0.0` confidence score instead of hallucinating.
* **Graceful Handling for rate limits:**  Handles the rate limit by waiting for the calculated time it takes for the tokens to be refilled.

## Stack Used
* **Backend:** FastAPI, Python 3.10+
* **Agentic Framework:** CrewAI, LangChain 
* **LLM:** Groq (Llama-3.1-8b-instant)
* **Search Provider:** DuckDuckGo Search (`ddgs`)
* **Validation:** Pydantic

## Prerequisites
* Python 3.10 or higher installed.
* A free [Groq API Key](https://console.groq.com/keys).

## Setup & Installation

**1. Clone the repository**
```bash
git clone https://github.com/NNoorFatima/Valid-Person-Finder-.git
cd Valid-Person-Finder-
```
**2. Create a Virtual environment**
```bash 
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```
**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Setup environment variables in the .env**
```bash
GROQ_API_KEY=your_groq_api_key_here
```

## How to run
**1. Start the FastAPI server**
```bash
uvicorn main:app --reload
```
**2. Access the Application**
<br>
Frontend UI: Open your browser and navigate to http://127.0.0.1:8000/static/index.html 

**3. Enter the name of the company and the desgination**

**4. Example output**
```bash
{
  "first_name": "Mark",
  "last_name": "Zuckerberg",
  "current_title": "CEO",
  "source_url": "[https://about.meta.com/](https://about.meta.com/)",
  "confidence_score": 0.95
}
```

## Agentic Architecture & Cross-Validation Methodology
To fulfill the bonus criteria, this tool employs a fully autonomous CrewAI pipeline rather than standard linear scripting.

**1. Query Generator:** Formulates 3-4 highly specific search strings (including site: operators).

**2. OSINT Researcher:** Executes searches using a rate-limit-optimized DuckDuckGo tool.

**3. Evidence Extractor:** Sifts through the noise to find strings that look like human names and matches them to the context of the role.

**4. Data Validator:** (Cross-Validation Step) This agent acts as a strict guardrail. It reviews the extracted evidence, checks multiple search snippets to ensure the data is corroborated by more than one source, and calculates a confidence score from 0.0 to 1.0.

**5. Formatter:** Enforces strict Pydantic schema adherence to ensure the final output is programmatic JSON without conversational filler.

## Demo Video 
link: https://drive.google.com/drive/folders/1D7V8t_2uy8LD-lwqEfjuIVxEF3fEvQTU?usp=drive_link
