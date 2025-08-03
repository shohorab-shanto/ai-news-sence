# news_sense_agent.py

import os
import asyncio
from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled
import logfire

logfire.configure(send_to_logfire=False)
set_tracing_disabled(True)
# --- Setup ---
# logfire.configure()
# logfire.instrument_openai_agents()
load_dotenv()

BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

if not BASE_URL or not API_KEY or not MODEL_NAME:
    raise ValueError("Please set BASE_URL, API_KEY, and MODEL_NAME.")

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

# --- Pydantic Schemas ---
class TrendingTopic(BaseModel):
    topic: str
    headlines: List[str]

class FactCheckResult(BaseModel):
    claim: str
    verdict: str
    evidence: List[str]

class SummaryResult(BaseModel):
    topic: str
    bullet_points: List[str]

# --- Tools ---
@function_tool
def get_trending_news(topic: str) -> TrendingTopic:
    dummy_data = {
        "AI": [
            "Meta releases new LLM",
            "Elon Musk announces Grok v2",
            "Anthropic raises $1B funding"
        ],
        "Finance": [
            "Stock market surges on tech gains",
            "Bitcoin hits new high"
        ]
    }
    headlines = dummy_data.get(topic, ["No trending headlines found"])
    return TrendingTopic(topic=topic, headlines=headlines)

@function_tool
def fact_check_claim(claim: str) -> FactCheckResult:
    # Dummy example: always refute
    return FactCheckResult(
        claim=claim,
        verdict="Unconfirmed",
        evidence=["No reliable sources found", "Ongoing speculation"]
    )

@function_tool
def summarize_news(article_text: str) -> SummaryResult:
    # Dummy summarization logic
    return SummaryResult(
        topic="Custom Article",
        bullet_points=[
            "Key point 1",
            "Key point 2",
            "Key point 3"
        ]
    )

# --- Specialized Agents ---
trending_agent = Agent(
    name="Trending News Agent",
    instructions="""
    Fetch trending news headlines related to a topic.
    Use the get_trending_news tool.
    """,
    tools=[get_trending_news],
    output_type=TrendingTopic,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
)

fact_checker_agent = Agent(
    name="Fact Checker Agent",
    instructions="""
    Verify user claims using retrieval and reasoning.
    Use fact_check_claim tool.
    """,
    tools=[fact_check_claim],
    output_type=FactCheckResult,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
)

summarizer_agent = Agent(
    name="News Summarizer Agent",
    instructions="""
    Summarize long article text into short bullet points.
    Use summarize_news tool.
    """,
    tools=[summarize_news],
    output_type=SummaryResult,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
)

conversation_agent = Agent(
    name="Conversation Agent",
    instructions="""
    Route user intent to the correct specialist agent: Trending, Fact Check, or Summarize.
    Use context clues in user query.
    """,
    handoffs=[trending_agent, fact_checker_agent, summarizer_agent],
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client)
)

# --- Main ---
async def main():
    user_inputs = [
        "What’s trending in AI today?",
        "Is OpenAI partnering with Apple?",
        "Summarize this: OpenAI released a new model that helps with math. It solves equations and explains steps."
    ]

    for query in user_inputs:
        print(f"\n🧠 Query: {query}")
        result = await Runner.run(conversation_agent, query)
        print("\n✅ Output:")
        print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
