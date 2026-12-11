from app.rag.retrieve import retrieve

RELEVANT = [
    "How many days do I have to request a refund?",
    "What is the refund window?",
    "How long does delivery take?",
    "Is shipping free for large orders?",
    "How are refunds paid back to me?",
    "Do you offer express delivery?",
]
IRRELEVANT = [
    "What is the capital of France?",
    "Who won the cricket world cup?",
    "How do I bake a chocolate cake?",
    "Tell me a joke",
    "What is the weather in Delhi?",
    "Explain quantum computing",
]


def top_score(question):
    hits = retrieve(question)
    return hits[0]["score"] if hits else 0.0


rel = sorted((top_score(q), q) for q in RELEVANT)
irr = sorted(((top_score(q), q) for q in IRRELEVANT), reverse=True)

print("RELEVANT questions (should score high):")
for s, q in rel:
    print(f"  {s:.3f}  {q}")
print("\nIRRELEVANT questions (should score low):")
for s, q in irr:
    print(f"  {s:.3f}  {q}")

lowest_relevant, highest_irrelevant = rel[0][0], irr[0][0]
print(f"\nLowest relevant: {lowest_relevant:.3f}   Highest irrelevant: {highest_irrelevant:.3f}")
if lowest_relevant > highest_irrelevant:
    print(f"Suggested cutoff: {(lowest_relevant + highest_irrelevant) / 2:.2f}")
else:
    print("The two groups overlap. Send me this output.")