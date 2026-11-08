"""Query-adaptive routing: classify a question and fill the branch's query spec.

Local and LLM-free: graph terms are found in the question, masked, and the
question's *shape* is classified (rules, nearest examples, or logistic regression).
"""
