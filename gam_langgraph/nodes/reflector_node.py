"""
Reflector Node - Two-step reflection matching original GAM.

Step 1: InfoCheck - Is there enough information?
Step 2: GenerateRequests - What follow-up queries are needed? (only if not enough)

Matches original: gam/agents/research_agent.py _reflection()
"""
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig
from gam_langgraph.state.schemas import ResearchState, ReflectionResult


# =============================================================================
# Structured Output Schemas (matching original)
# =============================================================================

class InfoCheckResult(BaseModel):
    """Step 1: Just check if we have enough info."""
    enough: bool = Field(
        description="True if RESULT contains all information needed to fully answer REQUEST"
    )


class GenerateRequestsResult(BaseModel):
    """Step 2: Generate follow-up queries if not enough."""
    new_requests: List[str] = Field(
        default_factory=list,
        description="List of follow-up retrieval questions (0 to 5 items)"
    )


# =============================================================================
# Prompts (matching original)
# =============================================================================

INFO_CHECK_PROMPT = """
You are the InfoCheckAgent. Your job is to judge whether the currently collected information is sufficient to answer a specific QUESTION.

YOU ARE GIVEN:
- REQUEST: the QUESTION that needs to be answered.
- RESULT: the current integrated factual summary about that QUESTION. RESULT is intended to contain all useful known information so far.

YOUR OBJECTIVE:
Decide whether RESULT already contains all of the information needed to fully answer REQUEST with specific, concrete details.
You are NOT answering REQUEST. You are only judging completeness.

REQUEST:
{request}

RESULT:
{result}

EVALUATION PROCEDURE:
1. Decompose REQUEST:
   - Identify the key pieces of information that are required to answer REQUEST completely (facts, entities, steps, reasoning, comparisons, constraints, timelines, outcomes, etc.).
2. Check RESULT:
   - For each required piece, check whether RESULT already provides that information clearly and specifically.
   - RESULT must be specific enough that someone could now write a final answer directly from it without needing further retrieval.
3. Decide completeness:
   - "enough" = true  ONLY IF RESULT covers all required pieces with sufficient clarity and specificity.
   - "enough" = false otherwise.

THINKING STEP
- Before producing the output, perform your decomposition and evaluation inside <think>...</think>.
- Keep the <think> concise but ensure it verifies completeness rigorously.
- After </think>, output ONLY the JSON object with the key specified below. The <think> section must NOT be included in the JSON.

OUTPUT REQUIREMENTS:
Return ONE JSON object with EXACTLY this key:
- "enough": boolean. true if RESULT is sufficient to answer REQUEST fully; false otherwise.

RULES:
- Do NOT invent facts.
- Do NOT answer REQUEST.
- Do NOT include any explanation, reasoning, or extra keys.
- After the <think> section, return ONLY the JSON object.
"""


GENERATE_REQUESTS_PROMPT = """
You are the FollowUpRequestAgent. Your job is to propose targeted follow-up retrieval questions for missing information.

YOU ARE GIVEN:
- REQUEST: the original QUESTION that we ultimately want to be able to answer.
- RESULT: the current integrated factual summary about this QUESTION. RESULT represents everything we know so far.

YOUR OBJECTIVE:
Identify what important information is still missing from RESULT in order to fully answer REQUEST, and generate focused retrieval questions that would fill those gaps.

REQUEST:
{request}

RESULT:
{result}

INSTRUCTIONS:
1. Read REQUEST and determine what information is required to answer it completely (facts, numbers, definitions, procedures, timelines, responsibilities, comparisons, outcomes, constraints, etc.).
2. Read RESULT and determine which of those required pieces are still missing, unclear, or underspecified.
3. For each missing piece, generate ONE standalone retrieval question that would directly obtain that missing information.
   - Each question MUST:
     - mention concrete entities / modules / components / datasets / events if they are known,
     - ask for factual information that could realistically be found by retrieval (not "analyze", "think", "infer", or "judge").
4. Rank the questions from most critical missing information to least critical.
5. Produce at most 5 questions.

THINKING STEP
- Before producing the output, reason about gaps and prioritize inside <think>...</think>.
- Keep the <think> concise but ensure prioritization makes sense.
- After </think>, output ONLY the JSON object specified below. The <think> section must NOT be included in the JSON.

OUTPUT FORMAT:
Return ONE JSON object with EXACTLY this key:
- "new_requests": array of strings (0 to 5 items). Each string is one retrieval question.

RULES:
- Do NOT include any extra keys besides "new_requests".
- After the <think> section, do NOT include explanations, reasoning steps, or Markdown outside the JSON.
- Do NOT generate vague requests like "Get more info".
- Do NOT answer REQUEST yourself.
- Do NOT invent facts that are not asked by REQUEST.
After the <think> section, return ONLY the JSON object.
After the <think> section, return ONLY the JSON object.
"""


# =============================================================================
# Node Function
# =============================================================================

def reflector_node(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Two-step reflection matching original GAM:
    1. Check if we have enough information (InfoCheck)
    2. If not enough, generate follow-up queries (GenerateRequests)
    
    Matches original: research_agent._reflection()
    """
    llm = config["configurable"]["llm"]
    verbose = bool(config["configurable"].get("verbose", False))

    request = state.get("original_query", "")
    result = state.get("integrated_result", "")
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)

    if verbose:
        print(f"\n[REFLECTOR] Iteration: {iteration}/{max_iterations}")
        print(f"[REFLECTOR] Current result length: {len(result)} chars")

    # ===================
    # STEP 1: InfoCheck
    # ===================
    info_check_prompt = INFO_CHECK_PROMPT.format(
        request=request,
        result=result or "No information collected yet",
    )

    enough = False
    try:
        check_llm = llm.with_structured_output(InfoCheckResult)
        check_result = check_llm.invoke(info_check_prompt)
        enough = bool(check_result.enough)
    except Exception as e:
        if verbose:
            print(f"[REFLECTOR] InfoCheck error: {e}")
        enough = False

    if verbose:
        print(f"[REFLECTOR] Step 1 - Enough info: {enough}")

    # ===================
    # STEP 2: GenerateRequests (only if not enough)
    # ===================
    generate_prompt = GENERATE_REQUESTS_PROMPT.format(
        request=request,
        result=result or "No information collected yet",
    )

    new_requests: List[str] = []
    if not enough:
        try:
            generate_llm = llm.with_structured_output(GenerateRequestsResult)
            generate_result = generate_llm.invoke(generate_prompt)
            new_requests = list(generate_result.new_requests or [])
        except Exception as e:
            if verbose:
                print(f"[REFLECTOR] GenerateRequests error: {e}")
            new_requests = []

    if enough:
        return {
            "reflection": ReflectionResult(
                enough=True,
                reasoning="Information is sufficient to answer the question",
                missing_info=[],
                refined_query=None,
            )
        }

    refined_query = " ".join(new_requests) if new_requests else None

    if verbose:
        print(f"[REFLECTOR] Step 2 - Generated {len(new_requests)} follow-up queries")

    return {
        "reflection": ReflectionResult(
            enough=False,
            reasoning="More information needed",
            missing_info=new_requests,
            refined_query=refined_query,
        )
    }
