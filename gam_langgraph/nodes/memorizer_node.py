import re
from langchain_core.runnables import RunnableConfig
from gam_langgraph.state.schemas import MemorizeState
from gam_langgraph.prompts.memorizer_prompt import MEMORIZE_PROMPT



def abstract_generator_node(state: MemorizeState, config: RunnableConfig) -> dict:
    """
    Generate memo/abstract for a session.
    
    If system_prompt is provided in config, it will be prepended as 'User Instructions'
    to align with original GAM behavior.
    """
    llm = config["configurable"]["llm"]
    verbose = bool(config["configurable"].get("verbose", False))
    
    # Get task metadata
    system_prompt = config["configurable"].get("system_prompt", "")
    addon = config["configurable"].get("memorizer_prompt_addon", "")
    task_type = config["configurable"].get("task_type", "")

    # Match original GAM behavior: include explicit page indices in memory context
    # so the memorizer can maintain consistent semantics across pages.
    memory_abstracts = state.get("memory_abstracts", [])
    if memory_abstracts:
        memory_context_lines = [
            f"Page {i}: {abstract}" for i, abstract in enumerate(memory_abstracts)
        ]
        memory_context = "\n".join(memory_context_lines)
    else:
        memory_context = "No memory currently."
    
    # 1. Base prompt components
    prompt_sections = [
        f"INPUT_MESSAGE:\n{state['session_content']}",
        f"MEMORY_CONTEXT:\n{memory_context}"
    ]
    
    # ====================================================================
    # VT TASK: BYPASS ABSTRACTION, EXTRACT VARIABLE ASSIGNMENTS ONLY
    # ====================================================================
    if task_type == "vt":
        final_prompt = f"""
You are a Variable Assignment Extractor for code analysis.

TASK: Extract EVERY variable assignment from the text below. Ignore all other content.

INPUT TEXT:
{state['session_content']}

EXTRACTION RULES:
1. Find all lines with pattern: VAR_X = [value or other_variable]
2. Output ONLY the assignments, one per line, in the order they appear
3. Include:
   - Direct assignments: VAR_Q = 9988
   - Chain assignments: VAR_W = VAR_Q
4. Exclude:
   - All non-assignment text (descriptions, filler, distractors)
   - Variable usage that isn't assignment (e.g., "if VAR_X > 5")

OUTPUT FORMAT:
Return assignments as comma-separated list: VAR_Q = 9988, VAR_W = VAR_Q, VAR_R = VAR_W

If no assignments found, output: "No matches found"

Extract now:
"""
    # ====================================================================
    # OTHER BENCHMARK TASKS: Use Addon System
    # ====================================================================
    elif addon:
        # Benchmark mode: Let the addon's specific persona and rules dominate.
        # This prevents conflicting with the base prompt's "ONE CONCISE PARAGRAPH" and "NO HEADINGS" rules.
        final_prompt = (
            f"{addon}\n\n"
            f"### INPUT DATA:\n{state['session_content']}\n\n"
            f"### TARGET QUERY / CONTEXT:\n{system_prompt or 'General summarization'}\n\n"
            f"### PREVIOUS CONTEXT:\n{memory_context}\n\n"
            "Respond based on the specific persona and rules defined above."
        )
    # ====================================================================
    # STANDARD MODE: Use default MemoryAgent prompt
    # ====================================================================
    else:
        template_prompt = MEMORIZE_PROMPT.format(
            memory_context=memory_context,
            input_message=state["session_content"]
        )
        if system_prompt:
            final_prompt = f"User Instructions: {system_prompt}\n\n System Prompt: {template_prompt}"
        else:
            final_prompt = template_prompt

    try:
        response = llm.invoke(final_prompt)
        memo = getattr(response, "content", None) or str(response)
        
        # Clean memo: remove <think> tags from reasoning models (Qwen, DeepSeek)
        memo = re.sub(r"<think>.*?</think>", "", memo, flags=re.DOTALL).strip()
    except Exception as e:
        if verbose:
            print(f"[MEMORIZE] Error generating abstract: {e}")
        memo = state["session_content"][:200]

    # Debug logging
    if verbose:
        print(f"\n[MEMORIZE] Session content length: {len(state['session_content'])} chars")
        if system_prompt:
            print(f"[MEMORIZE] Using system_prompt: {system_prompt[:80]}...")
        print(f"[MEMORIZE] Prompt sent to LLM length: {len(final_prompt)} chars")
        print(f"[MEMORIZE] Generated abstract ({len(memo)} chars): {memo[:200]}...")

    return {"current_memo": memo.strip()}
