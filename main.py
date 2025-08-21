import os

from fastapi import FastAPI
from crawl4ai import *
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel
from typing import List, Optional


app = FastAPI()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")


class MaterialURL(BaseModel):
    about_us_url: Optional[str] = None
    services_url: Optional[List[str]] = None
    news_url: Optional[List[str]] = None


@tool(
    "crawl_web_tool",
    args_schema={"type": "object", "properties": {
        "url": {"type": "string", "format": "uri"}}},
    description="Crawl a web page and return the content in markdown format.",
)
async def crawl_web_tool(url: str) -> str:
    """Crawl a web page and return the content in markdown format."""
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(
            url=url,
        )
        return result.markdown

@app.post("/crawl_web_tool", response_model=str)
async def crawl_web_tool(url: str) -> str:
    """Crawl a web page and return the content in markdown format."""
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(
            url=url,
        )
        return result.markdown


@app.post("/", response_model=dict)
async def crawl_web(
    homepage: str,
):
    llm = ChatOpenAI(
        model="gpt-4.1",
        temperature=0.3,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    agent = create_react_agent(
        model=llm,
        tools=[crawl_web_tool],
        response_format=MaterialURL.model_json_schema(),
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": f"""
            From the homepage {homepage}, please find and extract the following information:
            1. About Us URL
            2. Services URLs (if any)  
            3. News URLs (if any)

            Instructions of output:
            - Services URLs: your target is the list of URLs, each url should point to the page that describes a service provided by the company. Not the parent page of the services.
            - News URLs: A company may have multiple news. Your target is 30 most recent news URLs.
            If there are less than 30, return news in the last 3 months.
            Warning: Do not return a same news URL more than once.

            Return the information in JSON format with these keys:
            - about_us_url
            - services_url (array)
            - news_url (array)
        """
    }]})

    return {"homepage": homepage, "extracted_info": result["structured_response"]}
    # async for step in agent.astream({"messages": [{"role": "user", "content": f"""
    #         From the homepage {homepage}, please find and extract the following information:
    #         1. About Us URL
    #         2. Services URLs (if any)  
    #         3. News URLs (if any)

    #         Instructions of output:
    #         - Services URLs: your target is the list of URLs, each url should point to the page that describes a service provided by the company. Not the parent page of the services.
    #         - News URLs: A company may have multiple news. Your target is 30 most recent news URLs.
    #         If there are less than 30, return news in the last 3 months.
    #         Warning: Do not return a same news URL more than once.

    #         Return the information in JSON format with these keys:
    #         - about_us_url
    #         - services_url (array)
    #         - news_url (array)
    #     """
    # }]}, stream_mode="values"):
    #     step["messages"][-1].pretty_print()

    # return {"homepage": homepage, "extracted_info": "hello"}



@app.post("/company_analysis", response_model=dict)
async def company_analysis(
    about_us_url: str,
    services_url: Optional[List[str]] = None,
):
    """Endpoint to analyze a company based on its About Us and Services URLs."""
    llm = ChatOpenAI(
        model="gpt-4.1",
        temperature=0.3,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    agent = create_react_agent(
        model=llm,
        tools=[crawl_web_tool],
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": f"""
            #Role
            You are an expert in company analysis. Your task is to analyze a company based on its About Us and Services URLs.

            #Input
            - About Us URL: {about_us_url}
            - Services URLs: {', '.join(services_url) if services_url else 'None'}

            #Instructions
            1. You must focus on the key aspects of the company, including its mission, vision, and values.
            2. Analyze the services offered by the company and their unique selling points.
            3. Identify any notable achievements or recognitions mentioned in the provided URLs.
            4. Provide an overview of the company's history and background based on the information available.

            #Output
            Provide a comprehensive analysis of the company, including its mission, vision, and key services offered. 
            Use the information from the About Us and Services URLs to support your analysis.
            
            Return the analysis in JSON format with a key "analysis".
        """}]})

    return {"analysis": result["messages"][-1].content}



class ProblemsAnalysisInput(BaseModel):
    news_url: Optional[List[str]] = None
    job_info: Optional[str] = None


@app.post("/problems_analysis", response_model=dict)
async def problems_analysis(
    request: ProblemsAnalysisInput,
):
    """Endpoint to analyze problems based on news URLs."""
    llm = ChatOpenAI(
        model="gpt-4.1",
        temperature=0.3,
        max_tokens=None,
        timeout=None,
        max_retries=2,
    )
    agent = create_react_agent(
        model=llm,
        tools=[crawl_web_tool],
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": f"""
            #Role
            You are an expert in forecasting and analyzing problems that a company is facing.
            Your task is to forecast and analyze the problems based on the news URLs provided and any job information if available.

            #Input
            - Job Information (if any): {request.job_info if request.job_info else 'None'}
            - News URLs: {', '.join(request.news_url) if request.news_url else 'None'}

            #Instructions
            1. If news URLs are provided, crawl each URL to extract the content and summarize the key issues reported.
            2. If job information is provided, you can see what the company is looking for in terms of skills and qualifications. 
            From the recruitment list, you can check the recruitment content to understand the job content of the candidate after joining the company, thereby predicting the problem that the company needs to recruit human resources to solve.
            3. Identify the nature of the problems, their impact, and any responses from the company.
            4. Provide insights into how these problems may affect the company's reputation and operations.
            5. If there are multiple news articles, summarize the common themes or issues reported.
        """}]})

    return {"analysis": result["messages"][-1].content}
