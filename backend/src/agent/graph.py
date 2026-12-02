"""DeepResearch多智能体
由三个子智能体组成：
1. 计划阶段（图内，包含人机交互）
2. 研究智能体（子图）— 查询 → 搜索 → 评估循环
3. 写作智能体（子图）— 提纲 → 草稿 → 引用和润色
原有的单体图已重构，每个阶段都成为一个自包含、可独立测试的子图。
"""

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langchain_core.messages import AIMessage
from IPython.display import Image, display
from loguru import logger

from agent.configuration import Configuration
from agent.prompts import (
    get_current_date,
    plan_instructions,
    plan_reflection_instructions,
)
from agent.post import Post
from agent.state import OverallState
from agent.tools_and_schemas import PlanReflection
from agent.utils import (
    get_last_user_response,
    get_research_topic,
)
from agent.base_agent import Agent, JsonAgent
from agent.sub_agents import research_agent_graph, writer_agent_graph

load_dotenv()

GENERATE_PLAN_NODE = "generate_plan"
RESEARCH_AGENT_NODE = "research"
WRITER_AGENT_NODE = "write"


#关于计划的函数
def generate_plan(state: OverallState, config: RunnableConfig) -> dict:
    #从overllstate里面来得到基础字段，配置在RunnableConfig读取，返回一个字典
    """根据用户提交的主题生成研究计划。
    仅当计划状态为"未确认"时运行；重新提交时跳过。
    """
    if state.get("plan_status", "unconfirmed") != "unconfirmed":
        return {}
    #从 state 字典中读取 plan_status；如果没有这个字段，就返回 "unconfirmed"。
    #如果计划状态已经不是 unconfirmed，就跳过本次计划生成，并且不更新状态。
    configurable = Configuration.from_runnable_config(config)
    #从config里面读取配置并赋值给configurable,就是把外部传进来的配置，转换成项目内部可以直接使用的配置对象
    agent = Agent(model_id=configurable.query_generator_model)
    # 读取配置中的查询生成模型，
    # 创建 Agent 对象，并将模型名称传给 Agent 的 model_id 参数
    agent.set_step_prompt(plan_instructions)
    # 将研究计划提示词保存到 Agent 的 step_prompt 属性中，
    # 供后面的 agent.step() 使用
    response = agent.step(
        current_date=get_current_date(),
        research_topic=get_research_topic(
            state["messages"],
            [m.content for m in state.get("plan_messages", [])],
        ),
        research_proposal=state.get("plan", ""),
    )
    #调用agent.step()
    response = Post.extract_pattern(response, pattern="markdown")
    logger.info(f"[MainGraph] 生成的计划 ({len(response)} 字)")

    return {
        "messages": [AIMessage(content=response)],
        "plan": response,
        "plan_status": "unconfirmed",
        "plan_messages": [AIMessage(content=response)],
    }


def evaluate_plan(state: OverallState, config: RunnableConfig) -> str:
    """计划生成后的路由。

    返回值：

    "awaiting_plan_confirmation" — 停止，等待人工输入

    "replan" — 重新生成路线规划

    "confirm_plan" — 计划已提交确认，进入评估节点
    """
    if state.get("plan_status", "unconfirmed") == "unconfirmed":
        logger.info("[MainGraph] 等待用户确认计划")
        return "awaiting_plan_confirmation"
    #如果计划状态是 "unconfirmed"（刚生成还没确认），返回 "awaiting_plan_confirmation"。
    # 这个字符串对应一个名为 "awaiting_plan_confirmation" 的节点——那个节点是个 lambda 直接返回 state（第 134-136 行），没有出边。
    # 没有出边意味着图执行到这里就暂停，等待用户在前端确认。这就是人机交互的实现

    if not state.get("plan"):
        logger.info("[MainGraph] 没有计划可评估 → 重新计划")
        return "replan"

    logger.info("[MainGraph] 计划已提交确认 → 评估")
    return "confirm_plan"


def confirm_plan(state: OverallState, config: RunnableConfig) -> dict:
    """评估计划确认并设置新鲜度等级。

    仅当 plan_status 为 "confirmed"（用户已提交确认）时进入此节点。
    根据用户消息中的关键词或 LLM 评估结果，决定是进入研究阶段还是重新规划。
    """
    configurable = Configuration.from_runnable_config(config)
    context = get_last_user_response(state["messages"])

    if "开始研究" in context or "需求确认" in context:
        logger.info("[MainGraph] plan explicitly confirmed → research")
        return {"fresh_level": "medium"}

    agent = JsonAgent(model_id=configurable.query_generator_model, keys=PlanReflection)
    agent.set_step_prompt(plan_reflection_instructions)
    result = agent.step(
        research_proposal=state.get("plan", ""),
        context=context,
    )
    if result.satisfy:
        logger.info("[MainGraph] plan implicitly confirmed → research")
        return {"fresh_level": getattr(result, "fresh_level", "medium")}

    logger.info("[MainGraph] 计划未确认 → 重新计划")
    return {"plan_status": "unconfirmed"}


def route_after_confirm(state: OverallState) -> str:
    """计划确认后的路由：进入研究阶段或重新规划。"""
    if state.get("plan_status", "confirmed") == "unconfirmed":
        return "replan"
    return RESEARCH_AGENT_NODE

builder = StateGraph(OverallState, config_schema=Configuration)

builder.add_node(GENERATE_PLAN_NODE, generate_plan)
builder.add_node("confirm_plan", confirm_plan)
builder.add_node(
    "replan",
    lambda state, config: {"plan_status": "unconfirmed"},
)
builder.add_node(
    "awaiting_plan_confirmation",
    lambda state, config: state,
)

# -- 子图节点 --
builder.add_node(RESEARCH_AGENT_NODE, research_agent_graph)
builder.add_node(WRITER_AGENT_NODE, writer_agent_graph)

builder.add_edge(START, GENERATE_PLAN_NODE)
builder.add_conditional_edges(
    GENERATE_PLAN_NODE,
    evaluate_plan,
    ["confirm_plan", "replan", "awaiting_plan_confirmation"],
)
builder.add_conditional_edges(
    "confirm_plan",
    route_after_confirm,
    [RESEARCH_AGENT_NODE, "replan"],
)
builder.add_edge("replan", GENERATE_PLAN_NODE)
builder.add_edge(RESEARCH_AGENT_NODE, WRITER_AGENT_NODE)
builder.add_edge(WRITER_AGENT_NODE, END)

# -- compile --
graph = builder.compile(name="pro-research-agent")

# try:
#     display(Image(graph.get_graph().draw_mermaid_png(output_file_path="./多Agent版.png")))
# except Exception:
#     pass
