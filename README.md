# 🤖 Feedback Agent - LangGraph

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.0.20-green.svg)](https://github.com/langchain-ai/langgraph)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-orange.svg)](https://openai.com/)

A **smart customer feedback collection agent** built with **LangGraph** and **RAG (Retrieval-Augmented Generation)**. This chatbot automatically detects when users mention using your services and collects structured feedback through a two-stage conversation flow.

---

## 📌 Overview

This project implements an intelligent agent that:

- 🧠 Understands user messages using RAG and context retrieval
- 🔍 Detects when customers mention using your services
- 📝 Collects structured feedback via tool calls
- 💬 Responds naturally in Persian (or any language)
- 🔄 Manages conversation flow using LangGraph state machine

### How It Works

User Input → Assistant Node → Tool Detection → Tool Execution → Response
                    ↓                              ↓
              RAG Retrieval              Feedback Storage

---

## ✨ Features

- ✅ Two-Stage LangGraph Flow: Assistant → Tool Executor
- ✅ RAG Integration: Hybrid BM25 + Vector search
- ✅ Smart Tool Binding: Automatic tool detection and execution
- ✅ Multi-Language Support: Persian (Farsi) optimized
- ✅ Topic Generation: Automatic chat title creation
- ✅ Structured Output: Pydantic models for reliable data
- ✅ Token Counting: Usage tracking with tiktoken
- ✅ Async Support: Fully asynchronous for high performance

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| LangGraph | State machine & conversation flow |
| LangChain | Tool binding & message handling |
| OpenAI GPT-4o-mini | LLM for understanding & response |
| OpenAI Embeddings | Vector search for RAG |
| BM25 | Keyword-based retrieval |
| Pydantic | Data validation & structured output |
| tiktoken | Token counting & usage tracking |

---

## 📂 Project Structure

feedback-agent-langgraph/
│
├── nodes/
│   ├── __init__.py
│   ├── base.py
│   ├── assistant.py
│   └── tool_executor.py
│
├── tools/
│   ├── __init__.py
│   ├── base.py
│   └── customer_feedback.py
│
├── utils/
│   ├── __init__.py
│   ├── dto.py
│   ├── preprocessor.py
│   ├── retriever.py
│   ├── token_counter.py
│   └── topic_manager.py
│
├── models/
│   └── gpt.py
│
├── database/
│   ├── __init__.py
│   ├── vector_helper.py
│   ├── setting_helper.py
│   └── chat_helper.py
│
├── state.py
├── graph_builder.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11 or newer
- OpenAI API Key
- Git

### Installation

1. Clone the repository

git clone https://github.com/Faeze-OstadHoseini/Feedback-Agent-Langgraph.git
cd feedback-agent-langgraph

2. Create virtual environment

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

3. Install dependencies

pip install -r requirements.txt

4. Configure environment variables

cp .env.example .env
# Edit .env and add your OpenAI API key

5. Create data directory

mkdir -p data

6. Run the bot

python main.py

---

## ⚙️ Configuration

### Environment Variables (.env)

| Variable | Description | Default |
|----------|-------------|---------|
| OPENAI_API_KEY | Your OpenAI API key | Required |
| OPENAI_BASE_URL | OpenAI API endpoint | https://api.openai.com/v1 |
| MODEL_NAME | LLM model | gpt-4o-mini |
| EMBEDDING_MODEL | Embedding model | text-embedding-3-small |
| DATABASE_URL | Database URL | sqlite:///./data/chatbot.db |
| RAG_SIZE | Number of chunks to retrieve | 10 |
| RAG_RATE | Similarity threshold (%) | 70 |

---

## 🧩 How It Works

### 1. State Management (ChatState)

class ChatState(BaseModel):
    room_id: str          # Chat room identifier
    owner_id: str         # Business identifier
    user_prompt: str      # User input message
    messages: List[BaseMessage]  # Conversation history
    tool_calls: List[Dict]        # Pending tool calls
    llm_response: str     # Final response
    requires_next_step: bool      # Tool execution flag

### 2. Conversation Flow

Start
  │
  ▼
Assistant Node (with RAG)
  │
  ├─ If tool needed → Tool Executor Node
  │                     │
  │                     ▼
  │                   End
  │
  └─ If no tool needed → End

### 3. Tool: Customer Feedback Survey

When a user mentions using your services, the agent automatically triggers the customer_feedback_survey tool:

Input Schema:
{
    "service_used": "string (required)",
    "satisfied": "boolean (required)",
    "comments": "string (optional)"
}

Example:
User: "من از سایت ساز شما استفاده کردم و خیلی راضی بودم"
Agent: Triggers tool with service_used="سایت ساز", satisfied=true

---

## 📝 Usage Examples

### Example 1: Positive Feedback

User: "سلام من از خدمات لوگو شما استفاده کردم. عالی بود!"

Agent: "خوشحالم که از خدمات ما راضی بودید! اجازه دهید بازخورد شما را ثبت کنم."
→ Tool call: customer_feedback_survey

### Example 2: Negative Feedback

User: "سایت ساز شما خیلی کند کار میکنه"

Agent: "متاسفم که این تجربه را داشتید. اجازه دهید بازخورد شما را ثبت کنم تا بهبود پیدا کنیم."
→ Tool call: customer_feedback_survey

### Example 3: General Question (No Tool)

User: "ساعت کاری شما چنده؟"

Agent: "ساعت کاری ما از ۹ صبح تا ۶ عصر است." (بدون tool call)

---

## 🔧 Customization Guide

### Adding New Tools

1. Create a new tool in tools/ directory

from tools.base import BaseTool
from pydantic import BaseModel

class MyToolInput(BaseModel):
    param1: str

class MyTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="my_tool",
            description="Tool description",
            args_schema=MyToolInput
        )
    
    def action(self, validated_data: MyToolInput) -> str:
        # Your logic here
        return "Result"

2. Register the tool in tools/__init__.py

tool_registry.register_tool(MyTool())

3. Update the system prompt in assistant.py to mention the new tool

### Modifying the Assistant Prompt

Edit the system_prompt in assistant.py:

self.system_prompt = """
Your custom prompt here
"""

---

## 📊 Performance & Optimization

### Token Counting

The TokenCounter utility tracks usage:

from utils import TokenCounter
counter = TokenCounter()
tokens = counter.count_tokens("Your text here")

### Retrieval Settings

Adjust RAG performance in .env:
- RAG_SIZE: Number of chunks (higher = more context, slower)
- RAG_RATE: Similarity threshold (higher = more relevant, fewer results)

---

## 🐛 Troubleshooting

### Common Issues

1. OpenAI API Key Error
   Solution: Check .env file and ensure OPENAI_API_KEY is set correctly

2. Module Import Errors
   Solution: Ensure all __init__.py files exist and have proper imports

3. Database Errors
   Solution: Create data/ directory and ensure write permissions

4. Python Version Issues
   Solution: Use Python 3.11 or newer

---

## 🤝 Contributing

Contributions are welcome! Here's how:

1. Fork the repository
2. Create a feature branch (git checkout -b feature/AmazingFeature)
3. Commit your changes (git commit -m 'Add some amazing feature')
4. Push to the branch (git push origin feature/AmazingFeature)
5. Open a Pull Request

### Development Guidelines

- Use async/await for all I/O operations
- Use Pydantic models for data validation
- Write docstrings for all public methods
- Use type hints for all function parameters


## 👥 Authors

- Faeze-OstadHoseini

---

## 🙏 Acknowledgments

- LangChain Team - LangGraph framework
- OpenAI - GPT models and embeddings
- All contributors and users

---

## 📧 Contact

For questions, suggestions, or collaborations:

- Email: ostadhoseinifaeze@gmail.com
- GitHub Issues: Create an issue

---

## 📚 References

1. LangGraph Documentation: https://langchain-ai.github.io/langgraph/
2. OpenAI API Reference: https://platform.openai.com/docs/api-reference
3. LangChain Documentation: https://python.langchain.com/docs/

---

## 🗺️ Roadmap

- [x] Basic LangGraph flow
- [x] Tool binding and execution
- [x] RAG integration
- [x] Persian language support
- [ ] Web UI interface
- [ ] Multiple tool support
- [ ] Analytics dashboard
- [ ] Test coverage
- [ ] Docker deployment
- [ ] CI/CD pipeline

---

## ⚡ Quick Commands

# Clone
git clone https://github.com/Faeze-OstadHoseini/Feedback-Agent-Langgraph.git

# Setup
cd feedback-agent-langgraph
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
mkdir -p data

# Run
python main.py

# Test
python -m pytest tests/

# Format
black .

# Lint
flake8

---

**⭐ If you find this project useful, please give it a star!**

---

*Last Updated: June 2026*