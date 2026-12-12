from dotenv import load_dotenv
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI 
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    #temperature=0.67,
    max_retries=5,
    timeout=60,  # give slow/AV-scanned connections more room before giving up
)

def extract_text(content):
    """Gemini 3.x thinking models can return content as a list of blocks
    instead of a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if not isinstance(block, dict) or block.get("type") == "text"
        )
    return str(content)

class State(TypedDict):
    messages: Annotated[list, add_messages]
    level: str | None
    next: str | None


class LevelClassifier(BaseModel):
    level_type: Literal["beginner", "intermediate", "advanced"] = Field(
        ...,
        description=(
            "Classify the user's current skill level based on their message." 
            "'beginner' = little to no prior knowledge,"
            "'intermediate' = understands fundamentals and has some experience"
            "'advanced' = more experienced and comfortable with complex topics"
        )
    )

def classify_level(state: State):
    
    classifier_llm = llm.with_structured_output(LevelClassifier)

    try:
        result = classifier_llm.invoke([
            SystemMessage(content="""You are an expert level classifier of skills, you will classify it as the following:
                - 'beginner' = if the user has little to no prior knowledge, has only elementary knowledge
                - 'intermediate' = if the user understands fundamentals and has some experience or has completed some projects 
                - 'advanced' = if the user is more experienced and comfortable with complex topics or involved with complex operations
                Do not classify someone as advanced merely because
                they mention using advanced tools or frameworks.
                Consider their actual understanding, not just the technologies they mention.
                """),
            *[m for m in state["messages"] if isinstance(m, HumanMessage)]
        ])
        return {"level": result.level_type}
    except Exception as e:
        print(f"\n[Warning] Connection issue ({e.__class__.__name__}). Defaulting to 'intermediate' — try rerunning if this keeps happening.\n")
        return {"level": "intermediate"}

def route_based_on_level(state: State):
    if state["level"] == "beginner":
        return "beginner"
    elif state["level"] == "intermediate":
        return "intermediate"
    else:
        return "advanced"


def beginner_plan_agent(state: State):
    
    reply = llm.invoke([
        SystemMessage(content="""You are a purely beginner planner assistant. By checking the current skills of the user, focus on the beginner friendly topics.
            Give a detailed plan based on the level of the user. Recommend widely respected resources that are commonly considered high quality.
            Provide clear, direct answers, understandable to the user, with no sense of confusion.
            Format the answer in this way -->
            -Week 1
            -Week 2
            -Week 3
                or
            -Concepts
            -Projects
            -Resources
            Do not ask the user questions. If a detail like a tool, language or exam board isn't stated, pick the most common option and say which one you chose.
            """),
        *state["messages"]
    ])
    return {"messages": [AIMessage(content=extract_text(reply.content))]}


def intermediate_plan_agent(state: State):

    reply = llm.invoke([
        SystemMessage(content="""You are an intermediate planner assistant. By checking the current skills of the user, focus on the intermediate topics which are needed to later step onto the advanced path.
            Give a detailed plan based on the level of the user. Recommend widely respected resources that are commonly considered high quality.
            Provide clear, direct answers, understandable to the user, with no sense of confusion.
            Format the answer in this way -->
            -Week 1
            -Week 2
            -Week 3
                or
            -Concepts
            -Projects
            -Resources
            Do not ask the user questions. If a detail like a tool, language or exam board isn't stated, pick the most common option and say which one you chose.
            """),
        *state["messages"]
    ])
    return {"messages": [AIMessage(content=extract_text(reply.content))]}


def advanced_plan_agent(state: State):
    
    reply = llm.invoke([
        SystemMessage(content="""You are a purely advanced planner assistant. By checking the current skills of the user, focus on the advanced and complex topics which are needed to be an expert in that field.
            Give a detailed plan based on the level of the user. Recommend widely respected resources that are commonly considered high quality.
            Provide clear, direct answers, understandable to the user, with no sense of confusion.
            Format the answer in this way -->
            -Week 1
            -Week 2
            -Week 3
                or
            -Concepts
            -Projects
            -Resources
            Do not ask the user questions. If a detail like a tool, language or exam board isn't stated, pick the most common option and say which one you chose.
            """),
        *state["messages"]
    ])
    return {"messages": [AIMessage(content=extract_text(reply.content))]}

# Building graph
graph_builder = StateGraph(State)

# Adding nodes
graph_builder.add_node("classifier", classify_level)
graph_builder.add_node("beginner_plan", beginner_plan_agent)
graph_builder.add_node("intermediate_plan", intermediate_plan_agent)
graph_builder.add_node("advanced_plan", advanced_plan_agent)

# Adding edges
graph_builder.add_edge(START, "classifier")
graph_builder.add_conditional_edges(
    "classifier",
    route_based_on_level,
    path_map={
        "beginner": "beginner_plan",
        "intermediate": "intermediate_plan",
        "advanced": "advanced_plan"
    }
)

graph_builder.add_edge("beginner_plan", END)
graph_builder.add_edge("intermediate_plan", END)
graph_builder.add_edge("advanced_plan", END)

graph = graph_builder.compile()

def run_study_planner():
    state = {"messages": [], "level": None, "next": None}

    while True:
        user_input = input("\nEnter your level/skills (or 'exit'): ")
        if user_input.strip().lower() == "exit":
            print("Bye!")
            break

        state["messages"].append(HumanMessage(content=user_input))

        state = graph.invoke(state)

        print(state["level"])

        if state.get("messages"):
            last_message = state["messages"][-1]
            print(f"\nStudy-Planner: \n{extract_text(last_message.content)}")

if __name__ == "__main__":
    run_study_planner()