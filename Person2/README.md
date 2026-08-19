# JourneyGuard AI - Person 2 Gemini/LLM Intelligence Layer

A standalone Python package for the **JourneyGuard AI** hackathon implementing Person 2's LLM Intelligence & Recovery Strategy Layer.

It ingests Person 1's customer journey detection CSV output, validates the dataset against strict schemas, generates compact customer payloads, queries Google Gemini with structured Pydantic JSON schemas, handles caching and exponential backoff retries, provides deterministic fallback logic, and outputs an enriched 28-column CSV dataset.

---

## Package Architecture

```
journeyguard-ai/
├── ai/
│   ├── __init__.py           # Package exports
│   ├── schemas.py            # Pydantic Enums and GeminiAnalysis model
│   ├── prompts.py            # System prompt and prompt formatter
│   ├── fallback.py           # Grounded non-LLM fallback logic
│   ├── gemini_service.py     # Gemini SDK client, retry, & disk cache
│   └── csv_processor.py      # Input validation, batch execution, CSV serializer
├── tests/
│   └── test_ai_pipeline.py   # Comprehensive Pytest suite
├── data/
│   └── journeyguard_500_detection_output.csv  # Sample Person 1 input CSV
├── .env.example              # Environment variables template
├── requirements.txt          # Package dependencies
└── README.md                 # Package documentation
```

---

## Installation & Setup

1. **Clone/Navigate to package directory**:
   ```bash
   cd C:\Users\hasin\.gemini\antigravity\scratch\journeyguard-ai
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and set your API key:
   ```bash
   cp .env.example .env
   ```
   Set variables in `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

---

## Running Unit Tests

Execute the comprehensive test suite with mocked Gemini calls:
```bash
pytest tests/ -v
```

---

## Usage Example

Run the intelligence layer on the detection output CSV:

```python
from ai.csv_processor import process_detection_csv

# Process CSV input and generate 28-column enriched CSV output
summary = process_detection_csv(
    input_path="data/journeyguard_500_detection_output.csv",
    output_path="data/journeyguard_500_ml_gemini_final.csv"
)

# Print execution summary metrics
print("Run Summary:")
print(f"Total Customers Processed: {summary['total_customers']}")
print(f"Successful Gemini Responses: {summary['successful_gemini_responses']}")
print(f"Fallback Responses: {summary['fallback_responses']}")
print(f"Average AI Confidence: {summary['average_ai_confidence']}")
print(f"Recommended Actions: {summary['recommended_action_distribution']}")
```

---

## Input & Output Data Contracts

### Person 1 Input Columns (22 fields):
`customer_id`, `device`, `customer_type`, `cart_value`, `journey`, `session_duration_sec`, `checkout_duration_sec`, `payment_attempts`, `payment_failures`, `delivery_days`, `products_viewed`, `reviews_viewed`, `specifications_viewed`, `comparisons`, `support_contacts`, `previous_orders`, `discount_pct`, `abandoned`, `friction_type`, `abandonment_probability`, `risk_score`, `risk_level`

### Final Enriched CSV Output Columns (28 fields in exact order):
1. `customer_id`
2. `device`
3. `customer_type`
4. `cart_value`
5. `journey`
6. `session_duration_sec`
7. `checkout_duration_sec`
8. `payment_attempts`
9. `payment_failures`
10. `delivery_days`
11. `products_viewed`
12. `reviews_viewed`
13. `specifications_viewed`
14. `comparisons`
15. `support_contacts`
16. `previous_orders`
17. `discount_pct`
18. `abandoned`
19. `friction_type`
20. `abandonment_probability`
21. `risk_score`
22. `risk_level`
23. `ai_confidence` (Float [0.0 - 1.0])
24. `root_cause` (String explanation)
25. `evidence` (JSON array string)
26. `recommended_action` (Enum string)
27. `action_reason` (String rationale)
28. `recovery_priority` (Enum: LOW, MEDIUM, HIGH, CRITICAL)
