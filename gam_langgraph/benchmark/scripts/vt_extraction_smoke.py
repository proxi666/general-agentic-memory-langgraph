#!/usr/bin/env python3
"""
Quick unit test for VT extraction before full benchmark.

Tests:
1. Memorizer extracts raw assignments (not prose)
2. Answer extractor outputs comma-separated variable names
"""
import os
import sys

# Add project root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, project_root)

from gam_langgraph import MemoryAgent
from gam_langgraph.config import GAMConfig
from gam_langgraph.state.stores import InMemoryPageStore, InMemoryMemoryStore


def test_vt_memorization():
    """Test that VT memorizer extracts raw assignments."""
    print("\n" + "="*60)
    print("TEST 1: VT Memorization (Extraction Mode)")
    print("="*60)
    
    config = GAMConfig.for_benchmark()
    page_store = InMemoryPageStore()
    memory_store = InMemoryMemoryStore()
    
    # Get actual LLM object, not config
    memorize_llm = config.memorize_llm.to_langchain()
    
    memory_agent = MemoryAgent(
        llm=memorize_llm,
        page_store=page_store,
        memory_store=memory_store,
        verbose=True
    )
    
    # Synthetic VT chunk
    test_chunk = """
The weather is nice today and cloud computing is growing rapidly.
VAR_Q = 9988.
Markets are volatile with stock prices fluctuating.
VAR_W = VAR_Q.
Political tensions continue to rise in eastern regions.
VAR_R = VAR_W.
The economy shows mixed signals.
"""
    
    result = memory_agent.memorize(
        test_chunk,
        task_type="vt",
        system_prompt="Find all variables that are assigned the value 9988.",
        verbose=True
    )
    
    print(f"\n📊 RESULT:")
    print(f"   Abstract: {result.abstract}")
    
    # Assertions
    success = True
    if "VAR_Q = 9988" in result.abstract or "VAR_Q=9988" in result.abstract:
        print("   ✅ Found VAR_Q = 9988")
    else:
        print("   ❌ MISSING: VAR_Q = 9988")
        success = False
        
    if "VAR_W = VAR_Q" in result.abstract or "VAR_W=VAR_Q" in result.abstract:
        print("   ✅ Found VAR_W = VAR_Q")
    else:
        print("   ❌ MISSING: VAR_W = VAR_Q")
        success = False
        
    if "VAR_R = VAR_W" in result.abstract or "VAR_R=VAR_W" in result.abstract:
        print("   ✅ Found VAR_R = VAR_W")
    else:
        print("   ❌ MISSING: VAR_R = VAR_W")
        success = False
    
    # Negative check: should NOT contain verbose prose
    prose_indicators = ["weather", "economy", "cloud computing", "markets"]
    for indicator in prose_indicators:
        if indicator.lower() in result.abstract.lower():
            print(f"   ⚠️  WARNING: Contains unnecessary prose: '{indicator}'")
    
    return success


if __name__ == "__main__":
    print("\n🧪 VT EXTRACTION UNIT TEST")
    print("="*60)
    
    try:
        test1_pass = test_vt_memorization()
        
        print("\n" + "="*60)
        print("📊 FINAL RESULTS")
        print("="*60)
        print(f"   Test 1 (Memorization): {'✅ PASS' if test1_pass else '❌ FAIL'}")
        
        if test1_pass:
            print("\n🎉 All tests passed! Ready for full benchmark.")
        else:
            print("\n⚠️  Some tests failed. Review extraction logic.")
            
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
