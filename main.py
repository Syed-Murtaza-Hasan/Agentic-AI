import os
import time
import datetime
import yfinance as yf
import requests
from dotenv import load_dotenv
from typing import List, Dict, Any
import chainlit as cl
from PyPDF2 import PdfReader

from agents import (
    Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel,
    set_tracing_disabled, set_default_openai_client,
    function_tool, ModelSettings
)

# Load env
load_dotenv()

# Tracing disabled
set_tracing_disabled(disabled=True)

# 1. LLM Service (Gemini in OpenAI-compatible mode)
external_client: AsyncOpenAI = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# 2. LLM Model
llm_model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)

set_default_openai_client(external_client)

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
if not NEWSAPI_KEY:
    raise RuntimeError("Please set NEWSAPI_KEY in environment or .env")

# ------------------ TOOLS ------------------

@function_tool
def get_stock_data(ticker: str) -> Dict[str, Any]:
    """Fetch latest stock price and basic info using yfinance"""
    stock = yf.Ticker(ticker)
    hist = stock.history(period="5d")
    data = {
        "ticker": ticker,
        "last_close": hist["Close"].iloc[-1],
        "volume": hist["Volume"].iloc[-1],
        "5d_avg": hist["Close"].mean()
    }
    return data

@function_tool
def get_macroeconomic_news(query: str, page_size: int = 5, from_days: int = 3) -> str:
    """
    Use NewsAPI to fetch recent macroeconomic / finance news.
    - query: search keywords, e.g. "Pakistan economy interest rates State Bank of Pakistan"
    - page_size: how many top articles to return (max 100)
    - from_days: look-back window in days
    Returns a short human-friendly summary plus a bullet list of top articles (title, source, url).
    """
    if not NEWSAPI_KEY:
        return "Error: NEWSAPI_KEY not configured."

    url = "https://newsapi.org/v2/everything"
    from_dt = (datetime.datetime.utcnow() - datetime.timedelta(days=from_days)).isoformat("T") + "Z"
    params = {
        "q": query,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": min(max(1, page_size), 20),
        "from": from_dt,
        "apiKey": NEWSAPI_KEY,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
    except Exception as e:
        return f"Error: network failure when calling NewsAPI: {e}"

    if resp.status_code != 200:
        try:
            err = resp.json()
        except Exception:
            err = resp.text
        return f"Error: NewsAPI request failed ({resp.status_code}): {err}"

    data = resp.json()
    articles = data.get("articles", [])[:params["pageSize"]]

    if not articles:
        return f"No recent articles found for '{query}'."

    snippets = []
    bullets = []
    for a in articles:
        title = a.get("title") or ""
        src = a.get("source", {}).get("name", "unknown")
        url_ = a.get("url", "")
        desc = a.get("description") or ""
        snippets.append(f"{title} — {desc}")
        bullets.append(f"- {title} ({src})\n  {url_}")

    quick_summary = " | ".join(snippets[:3])  # up to 3 snippets concisely

    out = (
        f"NewsAPI results for '{query}' (last {from_days} days):\n\n"
        f"Quick signal summary: {quick_summary}\n\n"
        f"Top {len(bullets)} articles:\n" + "\n".join(bullets)
    )

    return out

@function_tool
def summarize_pdf(file_path: str) -> str:
    """Extract and summarize text from a PDF (e.g., SBP circulars or reports)."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages[:3]:
        text += page.extract_text() + "\n"
    # In real-world, send this text to LLM for summarization
    return f"Summary of {file_path[:30]}...: {text[:500]}..."

@function_tool
def get_current_date():
    """Get the current date."""
    return datetime.datetime.now().strftime("%d %B %Y")

# ------------------ AGENT ------------------

finance_agent: Agent = Agent(
    name="Finance Research Analyst",
    instructions="""
    You are a financial research analyst.
    - Use get_stock_data for stock insights.
    - Use get_macroeconomic_news for macro trends.
    - Use summarize_pdf for SBP circulars/reports.
    - Always provide clear, structured financial insights.
    """,
    model=llm_model,
    tools=[get_stock_data, get_macroeconomic_news, summarize_pdf, get_current_date],
    model_settings=ModelSettings(
        tool_choice="auto",
        parallel_tool_calls=False
    )
)

# ------------------ RUNNER ------------------

def run_agent(question: str):
    result: Runner = Runner.run_sync(finance_agent, question)
    return result

conversation: list = []

@cl.on_message
async def main(message: cl.Message):
    global conversation

    if len(conversation) == 0:
        response = run_agent(message.content)
        new_input = response.to_input_list() + [{"role": "user", "content": message.content}]
    else:
        new_input = conversation + [{"role": "user", "content": message.content}]

    response = run_agent(new_input)
    conversation = response.to_input_list()

    await cl.Message(
        content=f"📊 Analyst Report:\n\n{response.final_output}",
    ).send()
