from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import add_messages
from typing_extensions import Annotated


import operator


class OverallState(TypedDict):
    #一、对话和计划字段：

    messages: Annotated[list, add_messages]
    #对话的信息（完整的对话记录）
    plan: str
    #计划的文本保存
    plan_status: str
    #计划的状态
    plan_messages: Annotated[list, add_messages]
    #计划中的对话信息（只关注研究计划相关内容）

    #二、搜索字段：

    search_query: Annotated[list, operator.add]
    #保存已经搜索或执行过的关键词
    web_search_result: Annotated[list, operator.add]
    #保存网络搜索的反馈的段落
    sources_gathered: Annotated[list, operator.add]
    #保存搜索的引用来源
    initial_search_query_count: int
    #第一次研究时生成几个搜索词
    max_research_loops: int
    #最大的反思补搜轮数
    research_loop_count: int
    #当前进行第几轮的反思
    reasoning_model: str
    #保存用于推理、反思或写作的模型名称

    #三、写作字段：
    # WriterAgent 内部状态
    report_outline: str
    #保存报告大纲
    report_draft: str
    #保存写作的草稿

    #四、 ResearchAgent 循环控制：

    is_sufficient: bool
    #表示当前资料是否足够回答用户的问题
    knowledge_gap: str
    #表示当前资料缺失什么
    follow_up_queries: Annotated[list, operator.add]
    #保存反思节点生成的后续搜索词
    number_of_ran_queries: int
    #记录已经执行过的搜索任务数量，还用于生成搜索结果的内部编号
    # Debate-loop state (Critic ↔ Writer revision cycle)
    #五、WriterAgent 审稿循环字段
    critic_feedback: str
    #保存评论员对报告草稿的意见
    critic_score: float
    #评论员对报告的评分
    ready_for_polish: bool
    #是否可以下一步进入润色阶段
    revision_count: int
    #修改的次数
    max_revisions: int
    #最大的修改次数
    # KB lifecycle — set by Plan phase
    #六、知识库生命周期字段
    fresh_level: str     # "high" | "medium" | "low"
    #信息的时效性要求

class ReflectionState(TypedDict):
    is_sufficient: bool
    knowledge_gap: str
    follow_up_queries: Annotated[list, operator.add]
    research_loop_count: int
    number_of_ran_queries: int
    max_research_loops: int


class Query(TypedDict):
    query: str
    rationale: str


class QueryGenerationState(TypedDict):
    search_query: list[Query]


class WebSearchState(TypedDict):
    search_query: str
    id: str

class PlanState(TypedDict):
    plan: str


@dataclass(kw_only=True)
class SearchStateOutput:
    running_summary: str = field(default=None)  # Final report
