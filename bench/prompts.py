"""A small smoke-test prompt set, two prompts per kind of task.

Acceptance rates depend heavily on the task (code and rewriting tend to be easier to draft than
open-ended chat), so the benchmark reports them per category. Real benchmark subsets (GSM8K,
HumanEval, MT-Bench) come later in the week.
"""

PROMPTS = [
    {
        "category": "math",
        "text": "A bakery sells muffins for $3 each and cookies for $1.50 each. Maya buys 4 muffins "
        "and 6 cookies and pays with a $30 bill. How much change does she get? Explain step by step.",
    },
    {
        "category": "code",
        "text": "Write a Python function that returns the n-th Fibonacci number using a loop. "
        "Include a docstring and two example calls.",
    },
    {
        "category": "chat",
        "text": "What are three practical tips for staying focused while studying at home?",
    },
    {
        "category": "rewrite",
        "text": "Summarize in two sentences: The city council voted on Tuesday to extend library "
        "opening hours on weekends, citing a 40% rise in visitors since a new reading program "
        "began. The change takes effect next month and will be reviewed after six months.",
    },
    {
        "category": "math",
        "text": "Solve for x: 3(x - 4) + 7 = 2x + 9. Show your work.",
    },
    {
        "category": "code",
        "text": "Write a Python function that checks whether a string is a palindrome, ignoring "
        "case, spaces and punctuation. Add three test cases.",
    },
    {
        "category": "chat",
        "text": "Explain the difference between weather and climate to a ten-year-old.",
    },
    {
        "category": "rewrite",
        "text": "Rewrite this message in a formal tone: hey, can u send me the report by tmrw? "
        "my manager wants it before the meeting. thx",
    },
]
