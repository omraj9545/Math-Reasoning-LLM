import re

def clean_gsm8k_solution(answer_text: str) -> str:
    """
    Strip GSM8K inline calculator annotations like <<48/2=24>> while preserving
    every reasoning word, equation, and the final numerical answer verbatim.
    Also replaces the trailing '#### ' marker with a natural math conclusion.
    """
    text = str(answer_text).strip()
    text = re.sub(r"<<[^>]*>>", "", text)
    # Replace final '#### <ans>' line with natural English conclusion (keeps final number clean)
    text = re.sub(r"\n?####\s*([^\n]+)\s*$", r"\n\nTherefore, the final answer is \1.", text)
    return text.strip()
