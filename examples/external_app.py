"""Run after setting AGENTSENTINEL_ENDPOINT and AGENTSENTINEL_INGEST_API_KEY."""

from time import perf_counter

from agentsentinel import current_run_id, monitor, record_llm, record_tool


@monitor(project="DemoResearch")
def research_agent(question: str) -> str:
    print("Run", current_run_id())
    if not question:
        raise ValueError("A question is required")
    started = perf_counter()
    document = "SQLite stores the demo history."
    record_tool("lookup", duration_ms=(perf_counter() - started) * 1000)
    started = perf_counter()
    answer = f"Simulated answer: {document}"
    # Example counts only. A real client would read usage from its model response.
    record_llm(provider="Simulated", model="demo-model", input_tokens=12, output_tokens=6,
               duration_ms=(perf_counter() - started) * 1000)
    return answer


if __name__ == "__main__":
    print(research_agent("Where is history stored?"))
    try:
        research_agent("")
    except ValueError:
        print("The demo caught the original failure.")
