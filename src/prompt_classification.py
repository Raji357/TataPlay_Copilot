
"""Part D - Task 2: Prompt design and few-shot ticket classification."""

from pathlib import Path

import pandas as pd
import mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.llm_client import call_llm


# ---------------------------------------------------------
# 1. Load ticket and few-shot example data
# ---------------------------------------------------------

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

# Remove unreadable tickets
tickets["text"] = tickets["text"].fillna("").astype(str)
readable_tickets = tickets[
    tickets["text"].str.strip() != "..."
].copy()

print("Total tickets:", len(tickets))
print("Readable tickets:", len(readable_tickets))
print("Unreadable tickets removed:", len(tickets) - len(readable_tickets))

assert len(readable_tickets) == 146, (
    "Expected 146 readable tickets. Check tickets.csv."
)


# ---------------------------------------------------------
# 2. Convert LangChain messages into mock LLM messages
# ---------------------------------------------------------

def your_function(prompt_value):
    """Convert prompt messages and call the reliable LLM client."""

    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content,
        })

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=100,
    )


# ---------------------------------------------------------
# 3. Create the three classification prompts
# ---------------------------------------------------------

weak_system = "TICKET CLASSIFIER. Classify the ticket."

strong_system = """
TICKET CLASSIFIER

Role: You are a TataPlay customer support ticket classifier.

Task: Read the customer ticket and identify its main category.

Allowed labels:
- billing
- signal
- plan_change
- cancellation

Return only the label.
Do not provide explanations or additional text.
Do not create new labels.
"""


# Build few-shot examples in the exact format expected by mock_llm
example_text = "\n\n".join(
    f"Ticket: {row['text']}\nLabel: {row['label']}"
    for _, row in examples.iterrows()
)

few_shot_system = f"""
TICKET CLASSIFIER

Role: You are a TataPlay customer support ticket classifier.

Task: Classify the customer ticket using the examples below.

Allowed labels:
- billing
- signal
- plan_change
- cancellation

Examples:

{example_text}

Return only the label.
Do not provide explanations or additional text.
Do not create new labels.
"""


# ---------------------------------------------------------
# 4. Build LangChain classification pipeline
# ---------------------------------------------------------

def build_chain(system_prompt):
    """Build a prompt -> function -> string parser chain."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}"),
    ])

    chain = prompt | your_function | StrOutputParser()

    return chain


weak_chain = build_chain(weak_system)
zero_shot_chain = build_chain(strong_system)
few_shot_chain = build_chain(few_shot_system)


# ---------------------------------------------------------
# 5. Run classification experiments
# ---------------------------------------------------------

def run_classification(chain, experiment_name):
    """Classify all readable tickets after resetting mock LLM."""

    mock_llm.reset()

    predictions = []

    print(f"\nRunning {experiment_name}...")

    for index, row in readable_tickets.iterrows():
        prediction = chain.invoke({
            "ticket": row["text"]
        })

        predictions.append(str(prediction).strip())

    total_calls = mock_llm._state["calls"]
    rate_limit_recoveries = total_calls - len(readable_tickets)

    print("Completed:", len(predictions))
    print("Total mock API calls:", total_calls)
    print("Recovered rate limits:", rate_limit_recoveries)

    return predictions


weak_predictions = run_classification(
    weak_chain,
    "Weak prompt"
)

zero_shot_predictions = run_classification(
    zero_shot_chain,
    "Strong zero-shot prompt"
)

few_shot_predictions = run_classification(
    few_shot_chain,
    "Few-shot prompt"
)


# ---------------------------------------------------------
# 6. Evaluate classification results
# ---------------------------------------------------------

allowed_labels = {
    "billing",
    "signal",
    "plan_change",
    "cancellation",
}


def evaluate_predictions(name, predictions):
    """Calculate valid label count and accuracy."""

    valid_count = sum(
        prediction in allowed_labels
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            readable_tickets["true_category"]
        )
    )

    accuracy = correct_count / len(readable_tickets) * 100

    print(f"\n{name} Results")
    print("------------------------------")
    print("Valid labels:", valid_count, "/", len(readable_tickets))
    print("Correct predictions:", correct_count)
    print(f"Accuracy: {accuracy:.2f}%")

    return valid_count, correct_count, accuracy


weak_results = evaluate_predictions(
    "Weak prompt",
    weak_predictions
)

zero_shot_results = evaluate_predictions(
    "Strong zero-shot prompt",
    zero_shot_predictions
)

few_shot_results = evaluate_predictions(
    "Few-shot prompt",
    few_shot_predictions
)


# ---------------------------------------------------------
# 7. Save zero-shot and few-shot predictions
# ---------------------------------------------------------

output = readable_tickets[
    ["ticket_id", "true_category"]
].copy()

output["zero_shot"] = zero_shot_predictions
output["few_shot"] = few_shot_predictions

Path("outputs").mkdir(exist_ok=True)

output_path = Path("outputs/ticket_classification.csv")
output.to_csv(output_path, index=False)

print("\nSaved classification results to:", output_path)


# ---------------------------------------------------------
# 8. Display few-shot classification errors
# ---------------------------------------------------------

errors = output[
    output["true_category"] != output["few_shot"]
]

print("\nFew-shot classification errors:")
print("------------------------------")

if errors.empty:
    print("No classification errors.")
else:
    print(errors.to_string(index=False))

print("\nTotal few-shot errors:", len(errors))


# ---------------------------------------------------------
# 9. Display final comparison
# ---------------------------------------------------------

comparison = pd.DataFrame([
    {
        "Prompt": "Weak",
        "Valid Labels": weak_results[0],
        "Correct": weak_results[1],
        "Accuracy": f"{weak_results[2]:.2f}%",
    },
    {
        "Prompt": "Strong Zero-shot",
        "Valid Labels": zero_shot_results[0],
        "Correct": zero_shot_results[1],
        "Accuracy": f"{zero_shot_results[2]:.2f}%",
    },
    {
        "Prompt": "Few-shot",
        "Valid Labels": few_shot_results[0],
        "Correct": few_shot_results[1],
        "Accuracy": f"{few_shot_results[2]:.2f}%",
    },
])

print("\nFINAL PROMPT COMPARISON")
print(comparison.to_string(index=False))
