# Study Planner

A command-line study planner built with [LangGraph](https://github.com/langchain-ai/langgraph) and Google Gemini. You describe your current skills and what you want to learn, and it works out your level (beginner, intermediate or advanced) and returns a study plan written for that level.

## How it works

```
START -> classifier -> beginner_plan     -> END
                    -> intermediate_plan -> END
                    -> advanced_plan     -> END
```

1. **Classifier:** reads your messages and uses structured output to pick `beginner`, `intermediate` or `advanced`. It looks at what you actually understand, not just the tools you name. If the request fails, it defaults to `intermediate` and prints a warning.
2. **Router:** sends the conversation to the planner agent for that level.
3. **Planner agent:** a level-specific system prompt makes Gemini write a plan, either week by week or as concepts, projects and resources.

The conversation history is kept while the program runs, so you can follow up (for example, "make it 2 weeks"). The level is re-checked on every message, and history is not saved after you exit.

## Setup

Requires Python 3.10 or newer.

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

Create a `.env` file in the project folder (see `.env.example`):

```
GOOGLE_API_KEY=your-key-here
```

You can get a key from [Google AI Studio](https://aistudio.google.com/). 

## Usage

```bash
python main.py
```

```
Enter your level/skills (or 'exit'): I'm new to Python and want to learn data analysis

Study-Planner:
...
```

Type `exit` to quit.

## Configuration

The model name, temperature, retries and timeout are set where `llm` is created in `main.py`. Change the model there if you want a different Gemini model.


## Known limitations

- Plans come from the model's own knowledge, so check resource links and course names before relying on them.
- The three planner agents do not handle API errors yet, so a failed request can end the program.
- No persistence: history is lost when you exit.

