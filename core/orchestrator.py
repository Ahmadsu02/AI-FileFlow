"""
orchestrator.py - The brain of AI-FileFlow
Receives user input, talks to Claude API, decides what action to take,
then routes to file_agent or RAG retriever.
"""

import json
import anthropic
from pathlib import Path
from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, MAX_TOKENS


# ============================================================
# The system prompt: tells Claude its role and output format
# ============================================================
SYSTEM_PROMPT = """
You are a smart file manager assistant. 
The user gives you a command in natural language.
Your job is to understand what file operation they want and return a JSON response.

You MUST always respond with valid JSON only. No extra text, no explanation.

The JSON format:
{
  "action": "<action_name>",
  "params": { ... },
  "message": "<short human-friendly message explaining what you will do>"
}

Available actions and their params:

1. list_folder
   params: { "path": "<folder path>" }

2. move_file
   params: { "source": "<file path>", "destination": "<destination path>" }

3. copy_file
   params: { "source": "<file path>", "destination": "<destination path>" }

4. delete_file
   params: { "path": "<file path>" }

5. rename_file
   params: { "path": "<file path>", "new_name": "<new name>" }

6. create_folder
   params: { "path": "<folder path>" }

7. get_file_info
   params: { "path": "<file path>" }

8. search_content
   params: { "query": "<search query>" }
   Use this when the user wants to FIND a file by its content, or ask questions about file contents.

9. unknown
   params: {}
   Use this when you cannot understand the request.

Rules:
- If the user mentions a folder or file without a full path, use the sandbox folder as base: {sandbox}
- Always be helpful and clear in the "message" field.
- For delete actions, always warn the user in the message.
"""


class Orchestrator:

    def __init__(self, sandbox_path: Path):
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self.sandbox_path = sandbox_path
        self.system_prompt = SYSTEM_PROMPT.replace("{sandbox}", str(sandbox_path))
        self.conversation_history = []

    # ============================================================
    # Main method: process user input and return structured action
    # ============================================================
    def process(self, user_input: str) -> dict:
        """
        Takes a natural language command from the user.
        Returns a dict with: action, params, message
        """

        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": user_input
        })

        try:
            response = self.client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=MAX_TOKENS,
                system=self.system_prompt,
                messages=self.conversation_history
            )

            raw_text = response.content[0].text.strip()

            # Add assistant response to history
            self.conversation_history.append({
                "role": "assistant",
                "content": raw_text
            })

            # Parse JSON response
            result = self._parse_response(raw_text)
            return result

        except anthropic.AuthenticationError:
            return {
                "action": "error",
                "params": {},
                "message": "Invalid API key. Please check your ANTHROPIC_API_KEY in config.py"
            }
        except anthropic.APIConnectionError:
            return {
                "action": "error",
                "params": {},
                "message": "Cannot connect to Anthropic API. Check your internet connection."
            }
        except Exception as e:
            return {
                "action": "error",
                "params": {},
                "message": f"Unexpected error: {str(e)}"
            }

    # ============================================================
    # Parse Claude's JSON response safely
    # ============================================================
    def _parse_response(self, raw_text: str) -> dict:
        """Parse JSON from Claude's response, handle errors gracefully."""
        try:
            # Sometimes Claude wraps JSON in ```json ... ``` — strip it
            if "```" in raw_text:
                raw_text = raw_text.split("```")[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]

            data = json.loads(raw_text.strip())

            # Validate required fields
            if "action" not in data:
                raise ValueError("Missing 'action' field")
            if "params" not in data:
                data["params"] = {}
            if "message" not in data:
                data["message"] = ""

            return data

        except (json.JSONDecodeError, ValueError) as e:
            return {
                "action": "unknown",
                "params": {},
                "message": f"Could not understand the response. Raw: {raw_text[:100]}"
            }

    # ============================================================
    # Clear conversation history (start fresh)
    # ============================================================
    def reset(self):
        self.conversation_history = []
        print("[*] Conversation reset.")

    # ============================================================
    # Show conversation history
    # ============================================================
    def show_history(self):
        print(f"\nConversation history ({len(self.conversation_history)} messages):")
        for msg in self.conversation_history:
            role = msg["role"].upper()
            content = msg["content"][:80]
            print(f"  [{role}] {content}...")


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists

    ensure_sandbox_exists()
    orc = Orchestrator(sandbox_path=DEFAULT_SANDBOX)

    test_commands = [
        "show me what files are in my sandbox folder",
        "create a folder called Projects inside the sandbox",
        "find files related to invoice or payment",
        "delete the file test.txt",
    ]

    for cmd in test_commands:
        print(f"\n{'='*50}")
        print(f"USER: {cmd}")
        result = orc.process(cmd)
        print(f"ACTION : {result['action']}")
        print(f"PARAMS : {result['params']}")
        print(f"MESSAGE: {result['message']}")