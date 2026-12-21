import uuid

from langfuse import Evaluation, get_client

from agent import ask

dataset_name = "qa-agent-tools"

items = [
    ("endpoint-json", "Проверь https://httpbin.org/json", ["check_endpoint"]),
    ("endpoint-localhost", "Проверь http://localhost:8080/health", ["check_endpoint"]),
    (
        "json-schema",
        'Провалидируй {"id": "1"} по схеме {"type": "object", "properties": {"id": {"type": "integer"}}}',
        ["validate_json"],
    ),
    ("search-error", "Найди в интернете, из-за чего бывает java.net.SocketTimeoutException: Read timed out", ["web_search"]),
    (
        "endpoint-and-search",
        "Проверь https://httpbin.org/status/500 и найди, что обычно вызывает такую ошибку",
        ["check_endpoint", "web_search"],
    ),
    ("no-tools-regression", "Что такое регрессионное тестирование?", []),
]


def run_agent(*, item, **kwargs):
    messages = ask(item.input["user_input"], f"experiment-{uuid.uuid4().hex[:8]}")
    return {
        "tools": [call["name"] for m in messages if m.type == "ai" for call in m.tool_calls],
        "answer": messages[-1].text,
    }


def tools_evaluator(*, output, expected_output, **kwargs):
    called = sorted(set(output["tools"]))
    expected = sorted(expected_output["tools"])
    return Evaluation(
        name="tools_match",
        value=1 if called == expected else 0,
        data_type="BOOLEAN",
        comment=f"ожидались {expected}, вызваны {called}",
    )


def experiment_pass_rate(*, item_results, **kwargs):
    # упавшие примеры в item_results не попадают, поэтому делим на размер датасета
    total = len(dataset.items)
    passed = sum(evaluation.value for result in item_results for evaluation in result.evaluations)
    return Evaluation(
        name="experiment_pass_rate",
        value=passed / total,
        comment=f"{passed} из {total}",
    )


langfuse = get_client()
langfuse.create_dataset(name=dataset_name, description="Запрос и tools, которые должен вызвать агент")
for item_id, user_input, expected_tools in items:
    langfuse.create_dataset_item(
        id=f"{dataset_name}-{item_id}",
        dataset_name=dataset_name,
        input={"user_input": user_input},
        expected_output={"tools": expected_tools},
    )

dataset = langfuse.get_dataset(dataset_name)
result = dataset.run_experiment(
    name="qa-agent-tool-choice",
    task=run_agent,
    evaluators=[tools_evaluator],
    run_evaluators=[experiment_pass_rate],
    max_concurrency=1,
)

for item_result in result.item_results:
    for evaluation in item_result.evaluations:
        print(f"{evaluation.value} {item_result.item.input['user_input'][:60]} | {evaluation.comment}")
for evaluation in result.run_evaluations:
    print(f"{evaluation.name}: {evaluation.value:.2f} ({evaluation.comment})")
print(result.dataset_run_url)
langfuse.flush()
