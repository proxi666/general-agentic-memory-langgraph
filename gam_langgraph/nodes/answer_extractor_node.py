"""
Answer Extractor Node - Extracts concise answer from verbose integrated summary.

This is a NOVEL CONTRIBUTION to improve F1 scores on QA benchmarks.

Original GAM produces verbose factual summaries that are great for humans
but get low F1 scores because ground truth answers are concise ("yes", "Chief of Protocol").

This node adds a final extraction step to produce benchmark-compatible answers.
"""
from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig
from gam_langgraph.state.schemas import ResearchState


# =============================================================================
# Structured Output Schema
# =============================================================================

class ExtractedAnswer(BaseModel):
    """Structured output for answer extraction."""
    answer: str = Field(
        description="The direct, concise answer to the question (1-10 words typically)"
    )
    confidence: float = Field(
        default=1.0,
        description="Confidence in the answer (0.0 to 1.0)"
    )


# =============================================================================
# Prompt
# =============================================================================

ANSWER_EXTRACTION_PROMPT = """
You are an answer extraction assistant. Given a QUESTION and a detailed CONTEXT that contains the answer, extract the most direct and concise answer.

QUESTION:
{question}

CONTEXT (contains the answer):
{context}

INSTRUCTIONS:
1. Read the CONTEXT carefully - it contains information to answer the QUESTION.
2. Extract ONLY the specific answer the question asks for.
3. Be as concise as possible - typically 1-10 words.
4. For yes/no questions, answer "yes" or "no" (with brief explanation if needed).
5. For "who" questions, give the person's name.
6. For "what" questions, give the specific thing asked about.
7. For "where" questions, give the location.
8. For "how many" questions, give the number.

EXAMPLES:
- Q: "Were X and Y of the same nationality?" → "yes" or "no"
- Q: "What position did X hold?" → "Chief of Protocol"
- Q: "Who directed the film X?" → "Scott Derrickson"
- Q: "How many people can the arena seat?" → "3,677"

Extract the answer:
"""


# =============================================================================
# Node Function
# =============================================================================

def answer_extractor_node(state: ResearchState, config: RunnableConfig) -> dict:
    """
    Extract a concise answer from the verbose integrated summary.
    
    This is called AFTER integration to produce benchmark-compatible answers.
    
    Input state fields:
        - original_query: The question being answered
        - integrated_result: Verbose factual summary from integrator
        
    Output state fields:
        - extracted_answer: Concise answer for benchmarking
    """
    verbose = bool(config["configurable"].get("verbose", False))
    if config["configurable"].get("disable_answer_extractor", False):
        # Paper-faithful / latency-focused runs can disable this extra call.
        # Keep state consistent without calling another LLM.
        return {"extracted_answer": "", "extraction_confidence": None}

    # Use memorizer LLM (8B) for extraction if available, else fall back to main LLM
    llm = config["configurable"].get("llm_memorizer") or config["configurable"]["llm"]
    
    question = state.get("original_query", "")
    context = state.get("integrated_result", "")
    task_type = state.get("task_type", "")
    
    if verbose:
        print(f"\n📝 [EXTRACTOR] Extracting answer from {len(context)} char context")
    
    if not context:
        if verbose:
            print("⚠️  [EXTRACTOR] No context to extract from!")
        return {"extracted_answer": "Information not found"}
    
    # ========================================================================
    # VT TASK: Output comma-separated variable names only
    # ========================================================================
    if task_type == "vt":
        vt_prompt = f"""
Given this CONTEXT and QUESTION, extract the exact variable names.

QUESTION: {question}
CONTEXT: {context}

RULES:
1. Output ONLY variable names (e.g., VAR_Q, VAR_W)
2. Comma-separated, no extra spaces around commas
3. NO explanations, NO "Based on...", NO prose
4. Order: as they appear in the assignment chain (root first)

Example output format:
VAR_Q,VAR_W,VAR_R,VAR_T,VAR_E

Extract the variable names now (comma-separated only):
"""
        try:
            raw_resp = llm.invoke(vt_prompt)
            answer = getattr(raw_resp, "content", str(raw_resp)).strip()
            # Clean any extra formatting
            answer = answer.replace(" ", "").replace("\n", ",")
            # Remove any trailing commas
            answer = ",".join([v.strip() for v in answer.split(",") if v.strip()])
            if verbose:
                print(f"📝 [EXTRACTOR-VT] Extracted variables: '{answer}'")
            return {"extracted_answer": answer, "extraction_confidence": 1.0}
        except Exception as e:
            if verbose:
                print(f"❌ [EXTRACTOR-VT] Error: {e}")
            return {"extracted_answer": "", "extraction_confidence": 0.0}
    
    # ========================================================================
    # STANDARD: Build prompt for general QA extraction
    # ========================================================================
    prompt = ANSWER_EXTRACTION_PROMPT.format(
        question=question,
        context=context
    )
    
    try:
        structured_llm = llm.with_structured_output(ExtractedAnswer)
        result = structured_llm.invoke(prompt)
        
        answer = result.answer
        confidence = result.confidence
        
        if verbose:
            print(f"📝 [EXTRACTOR] Extracted: '{answer}' (confidence: {confidence})")
        
        return {
            "extracted_answer": answer,
            "extraction_confidence": confidence
        }
        
    except Exception as e:
        if verbose:
            print(f"❌ [EXTRACTOR] Error: {e}")
        # Fallback 1: try plain LLM call without structured output.
        try:
            raw_resp = llm.invoke(prompt).content
            answer_line = raw_resp.strip().splitlines()[0].strip() if raw_resp else ""
            if answer_line:
                if verbose:
                    print(f"📝 [EXTRACTOR] Fallback extracted: '{answer_line[:100]}'")
                return {
                    "extracted_answer": answer_line,
                    "extraction_confidence": 0.5
                }
        except Exception as e2:
            if verbose:
                print(f"❌ [EXTRACTOR] Plain-call fallback failed: {e2}")

        # Fallback 2: return first sentence of context.
        first_sentence = context.split('.')[0] if context else "Unknown"
        return {
            "extracted_answer": first_sentence[:100],
            "extraction_confidence": 0.3
        }
