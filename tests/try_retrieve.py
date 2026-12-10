from datetime import date

from app.rag.retrieve import retrieve


def show(title, **kwargs):
    print(f"\n=== {title}")
    hits = retrieve(**kwargs)
    if not hits:
        print("  (no results)")
    for h in hits:
        print(f"  {h['score']}  {h['source_file']}  v{h['version']}  | {h['text'][:70]}")


show("Customer, today -> expect v2 only", query="What is the refund window?")
show("As of 2025-06-01 -> expect v1", query="What is the refund window?", as_of=date(2025, 6, 1))
show("As of 2027-07-01 -> expect v3", query="What is the refund window?", as_of=date(2027, 7, 1))
show("Customer asks internal question -> expect NO internal doc",
     query="How much can agents approve for refunds without a manager?")
show("Agent asks the same -> expect internal guide",
     query="How much can agents approve for refunds without a manager?", role="agent")
show("Shipping question", query="How long does delivery take?")
show("Unrelated question", query="What is the capital of France?")