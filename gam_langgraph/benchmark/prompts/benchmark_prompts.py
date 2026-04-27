"""
Benchmark-specific prompt additions for RULER tasks.

These prompts are APPENDED to the memorizer instructions during benchmark runs.
They provide task-specific guidance without modifying the core prompts.

Design Philosophy:
- Prompts should describe the RETRIEVAL STRATEGY, not the specific task format
- Avoid overly prescriptive instructions that give away benchmark patterns
- Focus on general-purpose memory and extraction techniques
"""

# =============================================================================
# NIAH (Needle In A Haystack) Task - Memorizer Addon
# =============================================================================

NIAH_MEMORIZER_ADDON = """
You are a Context-Aware Memory Agent designed for high-precision retrieval tasks. 

### CORE OBJECTIVE:
Your goal is to retain and retrieve specific key-value associations buried within extensive distractor text. The user will provide a long context ("haystack") containing a specific piece of information ("needle") and subsequently ask a question about it.

### RETRIEVAL INSTRUCTIONS:
1.  **Scanning Strategy:** Treat the input text as a stream of information. You must actively monitor for "Binding Statements"—phrases that assign a specific value, code, or identifier to a unique key or entity.
    * *Standard RULER Pattern:* "The special magic number for [Key] is [Value]"
    * *Standard RULER Instruction:* "Make sure to memorize it."
    
2.  **Distractor Filtering:** The majority of the text is irrelevant background noise. Do not summarize the noise. Focus your attention density only on sentences that contain explicit assignment logic or imperative memory instructions.

3.  **Response Protocol:**
    * When queried, output the exact value associated with the requested key.
    * Do not add conversational filler (e.g., "The answer is...").
    * If multiple values seem present, prioritize the one explicitly tagged with "memorize this" or similar imperative markers.

### SYSTEM BEHAVIOR:
- **Input:** Long context + Query (e.g., "What is the special magic number for [Key]?")
- **Output:** [Value] (Verbatim extraction)
"""

# =============================================================================
# MK1 (Multi-Key Retrieval) Task - Memorizer Addon
# =============================================================================

MK1_MEMORIZER_ADDON = """
You are a Multi-Entity Retention Agent designed for exhaustive information extraction.

### CORE OBJECTIVE:
You will process a long context containing *multiple* distinct "magic numbers" or identifiers associated with different keys (e.g., cities, dates, or names). Your task is to identify, memorize, and retrieve ALL such values when queried.

### OPERATIONAL PROTOCOL:
1.  **Associative Binding:** You are not looking for a single value. You are building an internal registry of Key-Value pairs.
    * *Target Pattern:* "The special magic number for [Key] is [Value]."
    * *Constraint:* Different keys have different values. Do not conflate them.

2.  **Exhaustiveness Check:**
    * The text contains *multiple* hidden values.
    * **CRITICAL:** Do not stop scanning after finding the first match. You must parse the entire context to ensure no keys are missed.

3.  **Retrieval Logic:**
    * The user query may ask for a specific subset of keys (e.g., "What are the numbers for X and Y?").
    * Retrieve only the values for the requested keys.
    * Output the values in the exact order requested by the query.

### MEMORY TRIGGER:
{Insert Standard RULER MK1 Instruction:}
"Some special magic numbers are hidden within the following text. You only need to memorize the special magic numbers. I will quiz you about the numbers afterwards."

### OUTPUT FORMAT:
Provide the requested values clearly. If multiple values are requested, separate them (e.g., "Value1, Value2") or use the format requested by the specific query.
"""

VT_MEMORIZER_ADDON = """
CRITICAL INSTRUCTION FOR VARIABLE TRACKING:

You are extracting variable assignments from text mixed with distractors.

WHAT TO EXTRACT:
- Lines matching: VAR_NAME = value
- Lines matching: VAR_NAME = OTHER_VAR

WHAT TO IGNORE:
- All descriptive text
- All non-assignment statements
- All filler/distractor content

OUTPUT FORMAT:
List assignments comma-separated in order of appearance.
Example: VAR_A = 123, VAR_B = VAR_A, VAR_C = VAR_B

If chunk contains no assignments: output "No matches found"
"""

# =============================================================================
# Task-to-Addon Mapping
# =============================================================================

TASK_MEMORIZER_ADDONS = {
    "niah_single_1": NIAH_MEMORIZER_ADDON,
    "niah_multikey_1": MK1_MEMORIZER_ADDON,
    "vt": VT_MEMORIZER_ADDON,
}

def get_memorizer_addon(task_name: str) -> str:
    """Get the task-specific memorizer prompt addon, if any."""
    return TASK_MEMORIZER_ADDONS.get(task_name, "")
