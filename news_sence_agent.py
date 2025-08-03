# news_sense_agent.py
import os
import asyncio
from typing import List
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (
    Agent, OpenAIChatCompletionsModel, Runner, function_tool,
    InputGuardrail, GuardrailFunctionOutput, InputGuardrailTripwireTriggered
)
from dataclasses import dataclass
import logfire

# --- Load .env ---
load_dotenv()

# Configure Logfire manually (if .env fails)
logfire.configure()

logfire.instrument_openai_agents()

# --- Environment Variables ---
BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

if not BASE_URL or not API_KEY or not MODEL_NAME:
    raise ValueError("Please set BASE_URL, API_KEY, and MODEL_NAME in your .env")

# --- OpenAI Client ---
client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

# --- User Context ---
@dataclass
class UserContext:
    user_id: str
    interests: List[str] = None
    preferred_sources: List[str] = None

    def __post_init__(self):
        if self.interests is None:
            self.interests = []
        if self.preferred_sources is None:
            self.preferred_sources = []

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
    return FactCheckResult(
        claim=claim,
        verdict="Unconfirmed",
        evidence=["No reliable sources found", "Ongoing speculation"]
    )

@function_tool
def summarize_news(article_text: str) -> SummaryResult:
    return SummaryResult(
        topic="Custom Article",
        bullet_points=[
            "Key point 1",
            "Key point 2",
            "Key point 3"
        ]
    )

# --- Guardrail ---
async def content_guardrail(ctx, agent, user_input: str) -> GuardrailFunctionOutput:
    disallowed_terms = ["badword1", "badword2"]
    if any(term in user_input.lower() for term in disallowed_terms):
        return GuardrailFunctionOutput(
            output_info="Disallowed content detected",
            tripwire_triggered=True
        )
    return GuardrailFunctionOutput(output_info="Input allowed", tripwire_triggered=False)

content_guardrail_instance = InputGuardrail(guardrail_function=content_guardrail)

# --- Specialized Agents ---
trending_agent = Agent[UserContext](
    name="Trending News Agent",
    instructions="Fetch trending news using get_trending_news.",
    tools=[get_trending_news],
    output_type=TrendingTopic,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
)

fact_checker_agent = Agent[UserContext](
    name="Fact Checker Agent",
    instructions="Verify claims using fact_check_claim.",
    tools=[fact_check_claim],
    output_type=FactCheckResult,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
)

summarizer_agent = Agent[UserContext](
    name="News Summarizer Agent",
    instructions="Summarize news into bullet points using summarize_news.",
    tools=[summarize_news],
    output_type=SummaryResult,
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
)

# --- Controller Agent ---
conversation_agent = Agent[UserContext](
    name="Conversation Agent",
    instructions="""
    Route user queries to the correct agent:
    - If the query asks about current topics → Trending News Agent
    - If it asks for verification → Fact Checker Agent
    - If it asks to summarize text → News Summarizer Agent
    """,
    handoffs=[trending_agent, fact_checker_agent, summarizer_agent],
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    input_guardrails=[content_guardrail_instance],
)

# --- Main ---
async def main():
    user_context = UserContext(
        user_id="user_001",
        interests=["AI", "Finance"],
        preferred_sources=["Meta", "Elon Musk"]
    )

    user_inputs = [
        "What’s trending in AI today?",
        "Is OpenAI partnering with Apple?",
        "Summarize this: OpenAI released a new model that helps with math. It solves equations and explains steps."
    ]

    for query in user_inputs:
        print(f"\n🧠 Query: {query}")
        try:
            result = await Runner.run(conversation_agent, query, context=user_context)
            print("\n✅ Output:")
            print(result.final_output)
        except InputGuardrailTripwireTriggered as e:
            print("\n⚠️ GUARDRAIL TRIGGERED ⚠️")
            print(str(e))

if __name__ == "__main__":
    asyncio.run(main())
