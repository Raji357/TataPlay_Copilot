
"""Part D - Task 3: Pydantic structured ticket extraction."""

import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from src.llm_client import call_llm


# ---------------------------------------------------------
# 1. Define the Pydantic schema
# ---------------------------------------------------------

class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other",
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# ---------------------------------------------------------
# 2. Demonstrate Pydantic validation
# ---------------------------------------------------------

print("Pydantic validation demonstrations")

valid_demo = TicketRecord(
    subscriber_id="TP01234",
    category="billing",
    urgency="3",
    wants_refund=True,
)

print("String urgency converted to integer:", valid_demo.urgency)
print("Converted type:", type(valid_demo.urgency).__name__)

try:
    TicketRecord(
        category="billing",
        urgency=9,
        wants_refund=False,
    )
except ValidationError as exc:
    print("\nUrgency 9 validation error:")
    for error in exc.errors():
        print("Field:", error["loc"])
        print("Error type:", error["type"])

try:
    TicketRecord(
        category="refund",
        urgency=3,
        wants_refund=True,
    )
except ValidationError as exc:
    print("\nInvalid category validation error:")
    for error in exc.errors():
        print("Field:", error["loc"])
        print("Error type:", error["type"])


# ---------------------------------------------------------
# 3. Load all 150 tickets
# ---------------------------------------------------------

tickets = pd.read_csv("data/raw/tickets.csv")
tickets["text"] = tickets["text"].fillna("").astype(str)

print("\nTotal tickets:", len(tickets))


# ---------------------------------------------------------
# 4. Configure Pydantic output parser
# ---------------------------------------------------------

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)

system_prompt = """
TICKET EXTRACTOR

Extract the structured information from the customer support ticket.

Rules:
- subscriber_id: Extract TP followed by five digits, or null.
- category: Use only billing, signal, plan_change, cancellation, or other.
- urgency: Integer from 1 to 5.
- wants_refund: Boolean true or false.

Return only valid JSON matching the required schema.

{format_instructions}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{ticket}"),
]).partial(
    format_instructions=parser.get_format_instructions()
)


# ---------------------------------------------------------
# 5. Convert LangChain messages for the LLM client
# ---------------------------------------------------------

def your_function(prompt_value):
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
        max_tokens=300,
    )


chain = prompt | your_function | parser


# ---------------------------------------------------------
# 6. Extract records with retry handling
# ---------------------------------------------------------

def extract_ticket(ticket_text):
    """Try extraction and retry up to two times after validation errors."""

    prompt_value = prompt.invoke({"ticket": ticket_text})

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

    for attempt in range(1, 4):
        raw_response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300,
        )

        try:
            record = parser.parse(raw_response)
            return {
                "status": "success",
                "attempts": attempt,
                "record": record,
            }

        except Exception as exc:
            if attempt == 3:
                return {
                    "status": "manual_review",
                    "attempts": attempt,
                    "record": None,
                }

            # Keep the invalid assistant response in conversation history.
            messages.append({
                "role": "assistant",
                "content": raw_response,
            })

            # Tell the model exactly why validation failed.
            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR:\n"
                    + str(exc)
                    + "\nReturn corrected JSON only."
                ),
            })


# ---------------------------------------------------------
# 7. Process all tickets in file order
# ---------------------------------------------------------

mock_llm.reset()

results = []
successful_first_attempt = 0
successful_after_retry = 0
manual_review_count = 0

for index, row in tickets.iterrows():
    ticket_id = str(row["ticket_id"])
    ticket_text = str(row["text"])

    result = extract_ticket(ticket_text)

    if result["status"] == "manual_review":
        manual_review_count += 1
    elif result["attempts"] == 1:
        successful_first_attempt += 1
    else:
        successful_after_retry += 1

    output_record = {
        "ticket_id": ticket_id,
        "status": result["status"],
        "attempts": result["attempts"],
        "record": (
            result["record"].model_dump()
            if result["record"] is not None
            else None
        ),
    }

    results.append(output_record)

    if (index + 1) % 25 == 0:
        print(f"Processed {index + 1}/{len(tickets)} tickets")


# ---------------------------------------------------------
# 8. Save JSONL output
# ---------------------------------------------------------

Path("outputs").mkdir(exist_ok=True)

output_path = Path("outputs/ticket_extractions.jsonl")

with output_path.open("w", encoding="utf-8") as file:
    for item in results:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")


# ---------------------------------------------------------
# 9. Print evaluation summary
# ---------------------------------------------------------

valid_records = [
    item for item in results
    if item["record"] is not None
]

refund_count = sum(
    item["record"]["wants_refund"]
    for item in valid_records
)

null_subscriber_count = sum(
    item["record"]["subscriber_id"] is None
    for item in valid_records
)

print("\n========== EXTRACTION SUMMARY ==========")
print("Total tickets:", len(tickets))
print("Valid on first attempt:", successful_first_attempt)
print("Valid after retry:", successful_after_retry)
print("Manual review:", manual_review_count)
print("Total valid records:", len(valid_records))
print("Wants refund:", refund_count)
print("Null subscriber IDs:", null_subscriber_count)
print("Total mock API calls:", mock_llm._state["calls"])
print("Saved to:", output_path)
