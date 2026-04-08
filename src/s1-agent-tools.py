import json
import os
import subprocess
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)

SYSTEM_PROMPT = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a shell command.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
}]

def run_bash(command: str) -> str:
    print("(bash) {}".format(command))
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    return (result.stdout + result.stderr).strip()


def call_llm(prompt: str) -> str:
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL"),
        messages=[{"role": "system", "content": SYSTEM_PROMPT},{"role": "user", "content": prompt}],
        tools= TOOLS
    )
    return response

def agent_loop(messages: list):
    while True:
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL"),
            messages=messages,
            tools= TOOLS,
            max_tokens=8000
        )
        response_choices0 = response.choices[0]
        assistant_msg = {"role": "assistant", "content": response_choices0.message.content}
        if response_choices0.message.tool_calls:
            assistant_msg["tool_calls"] = [
                {"id": tc.id, "type": tc.type, "function": tc.function}
                for tc in response_choices0.message.tool_calls
            ]
        messages.append(assistant_msg)
        if not response_choices0.message.tool_calls:
            return

        # 调用工具
        tool_results = []
        tool_calls = response_choices0.message.tool_calls
        for tool_call in tool_calls:
            if tool_call.function.name == 'bash':
                arguments = json.loads(tool_call.function.arguments)
                command = arguments["command"]
                output = run_bash(command)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": output,
                })
        messages.extend(tool_results)





if __name__ == "__main__":
    history = []
    user_input = input("请输入问题: ")
    history.append({"role": "user", "content": user_input})
    agent_loop(history)
    response_content = history[-1]["content"]
    print(response_content)
