# 🧠 NewsSense – AI News Intelligence Agent

**NewsSense** is a multi-agent system built with the [OpenAI Agents SDK](https://github.com/openai/agents) that helps users:

- 📰 Track trending news  
- ✅ Verify claims using simulated RAG  
- 📝 Summarize articles into concise bullet points  

All interactions are validated via Pydantic and traced using [Logfire](https://logfire.dev/).

---

## ⚙️ Features

- 🤖 Multi-agent architecture (Conversation, Trending, Fact Checker, Summarizer)
- 🛠️ Tool-based agent functions (`get_trending_news`, `fact_check_claim`, `summarize_news`)
- ✅ Input/output validation via Pydantic
- 🔥 Logging and tracing with Logfire
- 📦 Dummy tools for simulation (no real API calls required)

---

## 🧪 Example Queries

- `What’s trending in AI today?` → Trending Agent
- `Is OpenAI partnering with Apple?` → Fact Checker Agent
- `Summarize this article...` → Summarizer Agent

---

## 🚀 Installation

### 1. Clone the Repo

```bash
git clone https://github.com/YOUR_USERNAME/news-sense.git
cd news-sense

python -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate

pip install -r requirements.txt

#ENV
# Base model config
BASE_URL=https://models.github.ai/inference/v1
API_KEY=your_api_key
MODEL_NAME=openai/gpt-4.1-nano

# Logfire project
LOGFIRE_PROJECT=yourusername/news-sense
LOGFIRE_WRITE_TOKEN=your_logfire_token

python news_sense_agent.py

