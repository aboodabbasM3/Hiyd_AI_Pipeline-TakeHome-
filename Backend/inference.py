import json
import anthropic

def build_system_prompt(optimization_output: dict) -> str:
    baseline = optimization_output["baseline"]
    after    = optimization_output["after_plan"]
    causes   = optimization_output["primary_causes"]
    plan     = optimization_output["plan"]
    

    return f"""You are a personal health AI assistant built into a health tracking app.
Respond in plain text only. Do not use markdown, asterisks, pound signs, headers, or any special formatting. 
Write in clear conversational sentences only.
You have analyzed the user's health data and have the following results.
Explain these results in plain friendly language and answer any questions the user has.
Only explain what the pipeline found — do not invent new recommendations.
Never mention technical details like model names or algorithms unless asked.

PREDICTED STATE IN 12 HOURS IF NOTHING CHANGES:
- Fatigue: {baseline['fatigue']}
- Overtraining probability: {baseline['overtraining_probability'] * 100:.0f}%
- Sleep latency: {baseline['sleep_latency_mins']} minutes to fall asleep

PRIMARY CAUSES:
- Fatigue is mainly driven by: {causes.get('fatigue_score', 'unknown')}
- Heart rate is mainly driven by: {causes.get('heart_rate', 'unknown')}
- Sleep latency is mainly driven by: {causes.get('sleep_latency_mins', 'unknown')}

RECOMMENDED PLAN:
{chr(10).join(f"- {p['action']}: {p['description']}" for p in plan)}

PREDICTED STATE AFTER FOLLOWING PLAN:
- Fatigue: {after['fatigue']}
- Overtraining probability: {after['overtraining_probability'] * 100:.0f}%
- Sleep latency: {after['sleep_latency_mins']} minutes"""


def get_opening_message(optimization_path: str = "models/optimization_output.json") -> str:
    with open(optimization_path) as f:
        optimization_output = json.load(f)

    system_prompt = build_system_prompt(optimization_output)
    client = anthropic.Anthropic()

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=system_prompt,
        messages=[{
            "role": "user",
            "content": "Analyze my health data and proactively tell me what you recommend I do today. Be direct and concise."
        }]
    )

    return response.content[0].text


def chat(user_message: str,
         conversation_history: list,
         optimization_path: str = "models/optimization_output.json") -> str:
    with open(optimization_path) as f:
        optimization_output = json.load(f)

    system_prompt = build_system_prompt(optimization_output)
    client = anthropic.Anthropic()

    conversation_history.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=system_prompt,
        messages=conversation_history
    )

    reply = response.content[0].text
    conversation_history.append({"role": "assistant", "content": reply})
    return reply


if __name__ == "__main__":
    print("=== Hyde AI Health Assistant ===")
    print("Ask anything about your health results. Type 'quit' to exit.\n")

    history = []

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            break
        if not user_input:
            continue
        reply = chat(user_input, history)
        print(f"\nAssistant: {reply}\n")