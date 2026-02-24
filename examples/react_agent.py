"""Example: Using Exa tools with a DSPy ReAct agent."""

import dspy

from exa_dspy import ExaContentsTool, ExaSearchTool

# Configure your LM
lm = dspy.LM("openai/gpt-4o-mini")
dspy.configure(lm=lm)

# Create Exa tools (uses EXA_API_KEY env var)
search = ExaSearchTool(num_results=3)
contents = ExaContentsTool(max_characters=3000)

# Build a ReAct agent with both tools
agent = dspy.ReAct("question -> answer", tools=[search, contents], max_iters=5)

# Ask a question that requires web search
result = agent(question="What are the latest breakthroughs in quantum computing in 2024?")
print(result.answer)
