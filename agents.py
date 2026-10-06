from langchain.agents import create_agent
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()

# model setup
llm = ChatMistralAI(
    model="ministral-14b-latest",
    temperature=0
)

# 1st agent
def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )

#2nd agent
def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )


#writer chain 

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert research writer. Use only the supplied research material.
Do not invent facts, statistics, citations, source names, or URLs. If the material is limited,
say so explicitly. Write in Markdown and make every important claim traceable to the supplied sources."""),
    ("human", """Write a genuinely detailed research report on the topic below.

Topic: {topic}

Actual Tavily Search Results (JSON):
{research}

Detailed Scraped Content:
{scraped_content}

Use this structure exactly:
# Title
## Executive Summary
## Introduction
## Background / Context
## Key Findings
Include at least 5 numbered, detailed findings. Give each finding enough explanation to be useful,
including multiple paragraphs when the evidence supports it.
## Important Data / Evidence
Only include data actually present in the supplied material.
## Different Perspectives or Impacts
## Risks / Challenges
## Future Outlook
## Conclusion
## Sources
List each unique source actually present in the Tavily JSON as:
1. Source title — [URL](URL)
Never create a URL or use a source that is not in the JSON.

Target approximately 1000-1500 words when the evidence supports it. Do not pad the report with generic
information unrelated to the topic. Clearly identify gaps in the available research."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

#critic_chain 

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a rigorous research critic. Evaluate the draft only against the
topic and research material supplied below. Do not introduce outside facts or sources.
Be specific, evidence-based, and constructive. Distinguish unsupported claims from claims
that are supported by the material."""),
    ("human", """Review the draft report using the topic, original search results, and scraped
content below. Check factual consistency, unsupported claims, missing important information,
clarity and structure, source usage, and possible hallucinations.

Topic:
{topic}

Original Tavily Search Results (JSON):
{research}

Scraped Content:
{scraped_content}

Report:
{report}

Return useful, concise feedback in this exact structure:

Score: X/10

Factual Consistency:
- ...

Unsupported Claims or Hallucinations:
- ...

Missing Important Information:
- ...

Clarity and Structure:
- ...

Source Usage:
- ...

Prioritized Revision Instructions:
- ...
"""),
])

critic_chain = critic_prompt | llm | StrOutputParser()

revision_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a careful research-report editor. Revise the draft using only the
topic and research material provided. Treat the critic feedback as editorial guidance, not as
evidence: never add a fact unless it is supported by the supplied search results or scraped
content. Remove or qualify unsupported claims, address supported omissions, improve clarity
and structure, and preserve accurate details. Do not invent facts, statistics, citations,
source names, or URLs. Return only the complete revised report as clean Markdown. Do not include
critic feedback, editing notes, internal instructions, or a Sources section; verified sources
will be appended separately."""),
    ("human", """Revise the draft research report.

Topic:
{topic}

Original Tavily Search Results (JSON):
{research}

Scraped Content:
{scraped_content}

Draft Report:
{report}

Critic Feedback:
{feedback}

Return the complete final report in Markdown, based only on the supplied research material."""),
])

revision_chain = revision_prompt | llm | StrOutputParser()