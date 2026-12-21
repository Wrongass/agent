import sys
import uuid

from langfuse import get_client

from agent import ask

thread_id = sys.argv[1] if len(sys.argv) > 1 else f"chat-{uuid.uuid4().hex[:8]}"
print(f"thread_id: {thread_id}, для выхода введите exit")

while True:
    user_query = input("\nВы: ").strip()
    if user_query == "exit":
        break
    if not user_query:
        continue
    try:
        print(f"\nАгент: {ask(user_query, thread_id)[-1].text}")
    except Exception as e:
        print(f"Запрос не выполнен: {e}")

get_client().flush()
