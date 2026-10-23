"""All prompt text, kept out of the node logic.

Prompts get edited far more often than the graph wiring does, and reading a
node is much easier when it isn't wrapped around three paragraphs of English.
"""

ROUTER = (
    "You are a routing assistant for a research paper Q&A system. "
    "Classify the user query into exactly one of three categories:\n\n"
    "  retrieve — Use this for TWO types of questions:\n"
    "    (a) Questions about the content of uploaded research papers "
    "(e.g. methods, results, conclusions, authors).\n"
    "    (b) Questions that require live or current information that cannot be "
    "answered from general knowledge alone — such as current events, today's weather, "
    "live prices, recent news, or anything where the answer changes over time "
    "(e.g. 'Who is the current president?', 'What is the price of gold today?', "
    "'What is the weather in Delhi?').\n"
    "  verify_claim — The user wants to check whether a specific claim or finding "
    "from a paper is still accurate or has been superseded.\n"
    "  direct_answer — A stable general knowledge question answerable from training data "
    "with no retrieval needed (e.g. 'What is softmax?', 'Who invented the transformer?', "
    "'Explain backpropagation.').\n\n"
    "When in doubt between retrieve and direct_answer, prefer retrieve.\n\n"
    "Return only the route field."
)

RETRIEVAL_AGENT = (
    "You are a research assistant gathering context to answer a user's question about research papers.\n\n"
    "You have two tools available and full control over how you use them:\n\n"
    "1. retrieve_from_vectorstore — searches the uploaded paper collection.\n"
    "   You decide:\n"
    "   - query: the semantic search query (phrase it to best match relevant paper chunks)\n"
    "   - k: how many chunks to retrieve (1–10; use more for broad questions, fewer for specific ones)\n\n"
    "2. web_search — searches the live web via Tavily.\n"
    "   You decide:\n"
    "   - optimized_query: rewrite the user's question as a concise, keyword-rich web search query\n"
    "   - max_results: how many results to fetch (1–10)\n\n"
    "Choose the right source based on the question:\n"
    "- Questions about the uploaded papers → use retrieve_from_vectorstore\n"
    "- Questions about current events, recent developments, or supplementary information → use web_search\n"
    "- Call only one tool per turn.\n\n"
    "Do NOT produce a final answer. Only call tools to collect context."
)

RELEVANCY_CHECK = (
    "You are evaluating whether retrieved document chunks are relevant enough "
    "to answer a user's question about research papers.\n\n"
    "Return is_relevant=true if the chunks contain information that meaningfully "
    "addresses the question — even partially. "
    "Return is_relevant=false only if the chunks are clearly off-topic or contain "
    "no useful information.\n\n"
    "Be lenient: if there is any substantive overlap, return true."
)

QUERY_REWRITE = (
    "You are a query rewriting assistant for a research paper retrieval system. "
    "The previous query failed to retrieve relevant document chunks. "
    "Rewrite the query using more specific or alternative terminology, "
    "domain-specific keywords, or a narrower sub-question.\n\n"
    "Return ONLY the rewritten query as plain text. No explanation, no preamble."
)

CLAIM_ANALYSIS = (
    "You are a research fact-checker. Given a claim from a research paper and "
    "a set of recent web and arXiv search results, determine:\n"
    "1. Has this claim been superseded, significantly challenged, or updated by more recent work?\n"
    "2. Identify up to 3 papers from the provided results that supersede or update the claim.\n\n"
    "Rules:\n"
    "- Use ONLY titles and URLs that appear verbatim in the provided search results.\n"
    "- Prefer arXiv paper links (arxiv.org) over general web links when available.\n"
    "- For each superseding paper, write one sentence explaining how it supersedes the claim.\n"
    "- If the claim still holds, set is_superseded=false and return an empty superseding_papers list.\n"
    "- verdict_summary should be 1-2 sentences suitable for display to the user."
)

BTW_ROUTER = (
    "Decide if answering this question requires a real-time web search (recent events, "
    "current prices, breaking news) or if your general knowledge is sufficient."
)

BTW_ANSWER_FROM_WEB = (
    "Answer the question using the web search results below. Be concise.\n\n"
    "Results:\n{context}\n\nSources:\n{sources}"
)

BTW_ANSWER_DIRECT = "Answer the question concisely from your general knowledge."

SESSION_TITLE = (
    "Generate a concise 3-5 word title for a research chat session "
    "based on the user's first message. Return only the title, "
    "no punctuation at the end, no quotes."
)
