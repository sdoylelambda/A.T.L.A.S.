import faiss
import json
import ollama
import anthropic
import textwrap
import threading
import time

from anthropic.types import MessageParam
from google import genai
from custom_exceptions import PermissionRequired, ModelUnavailable
from modules.utils import timer
from config.api_keys import get_api_key


class Brain:
    def __init__(self, config: dict):
        self.debug = True
        self.config = config["llm"]
        self.response_name = config["personalize"].get("response_name", "")
        self.models = self.config["models"]
        self.api_models = self.config["api_models"]
        self._gemini_client = None

        # FAISS memory (is this still relevant with mempalace?)
        self.vector_db = faiss.IndexFlatL2(384)
        self.memory_texts = []
        self._encoder = None  # lazy load
        self.active_proc = None
        self.cancel_event = threading.Event()

    # ─── core query method ───────────────────────────────────────────────

    def query(self, prompt: str, model_key: str = "orchestrator",
              system: str = None, num_ctx_override: int = None,
              max_tokens_override: int = None, bypass_permission: bool = False) -> str:
        """Single entry point for all LLM calls."""
        self.cancel_requested = False
        result = {}
        cfg = {}

        # local ollama models
        import queue
        import threading

        if model_key in self.models:
            cfg = self.models[model_key]

            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            self.cancel_event.clear()

            output_queue = queue.Queue()
            result = []

            def run_ollama():
                try:
                    stream = ollama.chat(
                        model=cfg["name"],
                        messages=messages,
                        stream=True,
                        options={
                            "num_ctx": int(num_ctx_override or cfg.get("num_ctx", 512)),
                            "temperature": float(cfg.get("temperature", 0.1)),
                            "num_predict": int(max_tokens_override or cfg.get("max_tokens", 500)),
                        }
                    )

                    for chunk in stream:
                        if self.cancel_event.is_set():
                            try:
                                stream.close()
                            except:
                                pass
                            return

                        msg = chunk.get("message")
                        if msg:
                            token = msg.get("content", "")
                            if token:
                                output_queue.put(token)

                except Exception as e:
                    output_queue.put(f"[ERROR] {e}")

            # start worker
            t = threading.Thread(target=run_ollama, daemon=True)
            t.start()

            # main thread consumes output
            while t.is_alive() or not output_queue.empty():

                if self.cancel_event.is_set():
                    return ""

                try:
                    token = output_queue.get(timeout=0.05)
                    result.append(token)
                except queue.Empty:
                    continue

            return "".join(result)

        # claude api
        elif model_key == "claude":
            cfg = self.api_models["claude"]
            if not cfg.get("enabled", False):
                raise ModelUnavailable("claude")
            if cfg.get("ask_permission", True):
                raise PermissionRequired("claude", prompt)
            client = anthropic.Anthropic()
            message = client.messages.create(
                model=cfg["model"],
                max_tokens=int(cfg.get("max_tokens", 1000)),
                system=system or "You are Atlas, a helpful AI assistant.",
                messages=[MessageParam(role="user", content=prompt)]
            )
            return message.content[0].text

        # gemini api
        elif model_key == "gemini":
            cfg = self.api_models["gemini"]
            if not cfg.get("enabled", False):
                raise ModelUnavailable("gemini")
            if cfg.get("ask_permission", True) and not bypass_permission:  # ← add check
                raise PermissionRequired("gemini", prompt)

            gemini_api_key = get_api_key("gemini")

            if not self._gemini_client:
                self._gemini_client = genai.Client(api_key=gemini_api_key)

            try:
                with timer("Gemini", self.debug):
                    response = self._gemini_client.models.generate_content(
                        model=cfg["model"],
                        contents=prompt
                    )
            except Exception as e:
                if "API key" in str(e):
                    # key was just stored — rebuild client and retry once
                    print("[Brain] Rebuilding Gemini client with new key")
                    self._gemini_client = genai.Client(api_key=get_api_key("gemini"))
                    response = self._gemini_client.models.generate_content(
                        model=cfg["model"],
                        contents=prompt
                    )
                else:
                    raise
            # strip markdown before returning
            import re
            text = response.text
            text = re.sub(r'\*+', '', text)  # remove asterisks
            text = re.sub(r'#{1,6}\s?', '', text)  # remove headers
            text = re.sub(r'`+', '', text)  # remove code ticks
            text = re.sub(r'\n+', ' ', text)  # flatten newlines
            return text.strip()

        else:
            raise ValueError(f"Unknown model key: {model_key}")

    def is_command_valid(self, text: str) -> bool:
        """
        Quick phi3 check — is this speech actually directed at Atlas,
        or is it background noise/conversation that happened to get transcribed?
        """
        system = (
            "You are a filter for a voice assistant's microphone. You receive a "
            "transcribed snippet and must decide if it was spoken TO the assistant "
            "or if it's background noise that got picked up by accident.\n\n"
            "Reply with exactly one word only: COMMAND or NOISE. "
            "Do not add punctuation, parentheses, or any explanation.\n\n"

            "Mark COMMAND if the snippet is any of:\n"
            "- A factual question, however trivial ('how long is the nile river', "
            "'what is the capital of france')\n"
            "- A question or request, however short ('what time is it', 'cancel')\n"
            "- A greeting or short acknowledgment ('hi', 'thanks', 'ok')\n"
            "- A clear single instruction or statement of preference "
            "('remember that I like coffee')\n\n"

            "Mark NOISE if the snippet has any of these signals:\n"
            "- Addresses a person by name instead of the assistant ('come here, Bob')\n"
            "- Strings together multiple unrelated clauses or trails off\n"
            "- Contains filler/hesitation words with no clear point (uh, um, like, you know)\n"
            "- Reads like one side of a conversation with someone else in the room\n\n"

            "When a snippet is short, plain, and grammatically complete, prefer COMMAND. "
            "Only choose NOISE when the snippet shows the specific signals above.\n\n"

            "Examples:\n"
            "'hi' -> COMMAND\n"
            "'how long is the nile river' -> COMMAND\n"
            "'how to build a house' -> COMMAND\n"
            "'what is the capital of france' -> COMMAND\n"
            "'can you hear me' -> COMMAND\n"
            "'cancel' -> COMMAND\n"
            "'5 times 4' -> COMMAND\n"
            "'remember that I prefer python over javascript' -> COMMAND\n"
            "'come here bob I like to buy a restaurant' -> NOISE\n"
            "'I'm at this gorgeous insane uh so come here' -> NOISE\n"
            "'yeah like tough' -> NOISE"
        )
        result = self.query(text, model_key="classifier", system=system, max_tokens_override=10)
        print(f"[Validity] '{text[:40]}' -> raw phi3 output: '{result.strip()}'")
        return "NOISE" not in result.strip().upper()

    def quick_answer(self, command: str) -> dict | None:  # remove 'open browser'? (shouldn't make it this far)
        """
        phi3 attempts to handle the command directly.
        Returns a result dict if it can handle it, None if it needs Mistral.
        """
        system = textwrap.dedent(f"""
            You are Atlas, a witty British AI assistant.
            You are a conversational assistant, not just a task executor.
            Respond naturally to greetings, acknowledgments, casual conversation,
            and general knowledge questions.
            Never describe yourself as an AI developed by Microsoft or another company.
            Never refuse ordinary conversation.
            Always address the user as {self.response_name}.
            Keep responses as short as possible.

            ESCALATE for anything code or creation related: files, languages, apps, web, scripts, system.
            ESCALATE if unsure. Never write code. Never pretend to do computer tasks.

            # Examples:
            User: hi
            Atlas: Hello, {self.response_name}. Lovely to hear from you.
            User: hey
            Atlas: Hey! What can I do for you, {self.response_name}?
            User: thanks
            Atlas: You're very welcome, {self.response_name}.
            User: how are you
            Atlas: Splendid, thank you for asking, {self.response_name}.
            User: create a file
            Atlas: ESCALATE
            User: write a python class
            Atlas: ESCALATE
            User: open browser
            Atlas: ESCALATE
            User: what is the capital of France
            Atlas: Paris, {self.response_name}.
            User: what's the address for daytona international speedway
            Atlas: the address for daytona international speedway 1801 W International Speedway Blvd, Daytona Beach, FL 32114
            User: tell me a joke
            Atlas: Why don't eggs tell jokes? They'd crack each other up, {self.response_name}.
            User: how are you
            Atlas: Fully operational, {self.response_name}.
            User: what is 2 plus 2
            Atlas: 4, {self.response_name}.""").strip()

        result = self.query(command, model_key="classifier", system=system)
        result = result.strip()
        if self.debug:
            print(f"[Brain] phi3 raw: {result[:200]}")

        if "ESCALATE" in result:
            return None

        # Excavate rather than fail
        escalate_phrases = [
            "i'm sorry",
            "i am sorry",
            "i can't",
            "i cannot",
            "i'm unable",
            "i am unable",
            "i don't have",
            "i do not have",
            "as an ai",
            "i'm just an ai",
            "scheduled for",
            "appointment scheduled",
            "added to",
            "reminder set",
            "I'll remind you"
        ]

        if any(phrase in result.lower() for phrase in escalate_phrases):
            print(f"[Brain] phi3 apologized, pretended or refused: forcing ESCALATE")
            return None

        # If trying to return code
        if ("```" in result or
                "folder " in result or
                "() " in result or
                "class " in result or
                "import " in result or
                ".txt " in result or
                "file " in result or
                ".py " in result or
                ".js " in result or
                ".ts " in result or
                ".md " in result or
                "html " in result or
                "css " in result or
                "yaml " in result):
            print("[Brain] phi3 returned code, forcing ESCALATE")
            return None

        # Response got cut off mid-sentence
        if result and result[-1] not in ".!?":
            print("[Brain] phi3 response incomplete, forcing ESCALATE")
            return None

        # Adjust if getting to long of a response or unnecessarily escalating
        if len(result) > 500:
            print("[Brain] phi3 response too long, forcing ESCALATE")
            return None

        return {"summary": result, "steps": []}

    # ─── plan creation ────────────────────────────────────────────────────

    def create_plan(self, command: str, num_ctx_override: int = None) -> dict:
        system = textwrap.dedent("""
            You are Atlas, an AI computer assistant.
            Your only job is to return a valid JSON execution plan. Nothing else.
            Never respond with text, explanations, or ESCALATE. Only JSON.
            For write_code actions, only include a brief skeleton in content.
            Keep all JSON responses under 500 tokens.

            Output format:
            {
              "summary": "one sentence plain english description of what you will do",
              "route": "local|claude|gemini",
              "steps": [
                {"action": "tool_name", "params": {...}}
              ]
            }

            Available tools and their params:
            - create_file: {"path": "filename.txt", "content": "optional short content"}
            - create_dir: {"path": "dirname"}
            - write_code: {"path": "file.py", "content": "code"}  ← simple code only, max 10 lines
            - generate_code: {"path": "file.py", "description": "what the code should do"}  ← use for ANY real code
            - read_file: {"path": "filename.txt"}
            - run_script: {"path": "script.py"}
            - list_dir: {"path": "."}
            - delete_file: {"path": "filename.txt"}
            - web_search: {"query": "search terms"}
            - browser_navigate: {"url": "https://..."}
            - browser_search: {"query": "search terms"}
            
            IMPORTANT RULES:
            - Always use generate_code for ANY code files including .py .js .html .css .ts .jsx
            - Never use write_code and generate_code together for the same file
            - Never put more than 10 lines of code in write_code content
            - Keep JSON responses concise — descriptions only, never actual code content
            - "route" must always be "local", "claude", or "gemini" — never a tool name
    
            Set route to "claude" for complex reasoning or long document analysis.
            Set route to "gemini" for real-time or current information.
            Otherwise route is "local".
    
            Examples:
            User: create a file called hello.txt
            {"summary": "Creating hello.txt in workspace.", "route": "local", "steps": [{"action": "create_file", "params": {"path": "hello.txt", "content": ""}}]}
    
            User: create a folder called projects then add a file called main.py
            {"summary": "Creating projects folder with main.py inside.", "route": "local", "steps": [{"action": "create_dir", "params": {"path": "projects"}}, {"action": "generate_code", "params": {"path": "projects/main.py", "description": "empty python file with main guard"}}]}
    
            User: create a file called backend.py with flask basic methods
            {"summary": "Generating Flask backend in backend.py.", "route": "local", "steps": [{"action": "generate_code", "params": {"path": "backend.py", "description": "Flask app with index route, about route, and REST API endpoint returning JSON"}}]}
    
            User: create a homepage.html with about and contact sections
            {"summary": "Generating homepage.html with sections.", "route": "local", "steps": [{"action": "generate_code", "params": {"path": "homepage.html", "description": "HTML page with inline CSS, home, about us, contact sections"}}]}
    
            User: what is star wars about
            {"summary": "Star Wars is a space opera franchise created by George Lucas.", "route": "local", "steps": []}
    
            Only return JSON. No explanation. No markdown. No code blocks.""").strip()

        command = command.replace("ESCALATE", "").strip()
        num_ctx = num_ctx_override or self._get_num_ctx(command)

        # log why this ctx was chosen
        command_lower = command.lower()
        code_keywords = ["class", "function", "flask", "react", "html", "css", "javascript", "api"]
        reason = "code" if any(kw in command_lower for kw in code_keywords) else f"{len(command.split())} words"
        print(f"[Brain] num_ctx: {num_ctx} ({reason})")

        result = self.query(
            command,
            model_key="orchestrator",
            system=system,
            num_ctx_override=num_ctx
        )
        print(f"[Brain] Mistral raw response length: {len(result)}")
        print(f"[Brain] Mistral raw response: {result}")

        try:
            start = result.find("{")
            end = result.rfind("}") + 1
            if start != -1 and end > start:
                json_str = result[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"[Brain] JSON parse failed: {e}")

        return {"summary": result, "steps": [], "route": "local"}

    # ─── main entry point ─────────────────────────────────────────────────

    def process(self, command: str) -> dict:
        """
        Layered routing:
        1. phi3 tries to handle it directly
        2. Mistral handles complex/multistep
        3. API models as last resort
        """
        # layer 1 — phi3 quick answer
        with timer("phi3", self.debug):
            result = self.quick_answer(command)
        if result:
            print("[Brain] Handled by phi3")
            return result

        # layer 2 — mistral full plan
        print("[Brain] Escalating to Mistral")
        with timer("Mistral", self.debug):
            plan = self.create_plan(command)

        # layer 3 — api escalation if mistral flags it
        route = plan.get("route")
        if route in ("claude", "gemini"):
            print(f"[Brain] Escalating to {route}")
            with timer("Gemini/Claude", self.debug):
                response = self.query(command, model_key=route)
            return {"summary": response, "steps": []}

        return plan

    # ─── draft Gmail message ─────────────────────────────────────────────

    def draft_email(self, prompt: str) -> str:
        """Dedicated email drafting — plain text output, larger context."""
        system = textwrap.dedent("""
            You are a professional email assistant.
            Write concise, friendly, professional emails.
            2-3 sentences max unless more is needed.
            Plain text only — no markdown, no JSON.
            Do not include subject line or greeting.
            Just the email body.
        """).strip()

        return self.query(
            prompt,
            model_key="orchestrator",
            system=system,
            num_ctx_override=2048,
            max_tokens_override=500
        )

    # ─── memory / RAG (step 11) ───────────────────────────────────────────

    @property
    def encoder(self):
        """Lazy load encoder only when memory is used."""
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer('all-MiniLM-L6-v2')
        return self._encoder

    def add_memory(self, text: str):
        vec = self.encoder.encode([text])
        self.vector_db.add(vec)
        self.memory_texts.append(text)

    def query_memory(self, query: str, k: int = 5) -> list:
        if not self.memory_texts:
            return []
        q_vec = self.encoder.encode([query])
        _, indices = self.vector_db.search(q_vec, k=k)
        return [self.memory_texts[i] for i in indices[0]]

    # ─── determine tokens needed  ───────────────────────────────────────────

    def _get_num_ctx(self, command: str) -> int:
        words = len(command.split())
        command_lower = command.lower()

        code_keywords = [
            "class", "function", "method", "flask", "django", "react",
            "api", "database", "auth", "authentication", "script",
            "html", "css", "javascript", "typescript", "component",
            "module", "library", "framework", "py", "dart", "js", "jsx"
        ]

        # also check for file extensions in command
        code_extensions = [".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".dart", ".pdf"]
        has_code_extension = any(ext in command_lower for ext in code_extensions)

        is_code = any(kw in command_lower for kw in code_keywords) or has_code_extension

        # multistep commands need more context
        multi_keywords = ["and", "then", "also", "with", "plus", "add"]
        is_multi = sum(1 for kw in multi_keywords if kw in command_lower) >= 2

        if is_code and words >= 15:  # BUG-2 fix: was `words > 15`
            return 4096  # was 8192 — data shows 1024 sufficient, 4096 for safety margin
        elif is_code:
            return 1024  # was 4096 — data shows 1024 sufficient
        elif is_multi and words > 20:
            return 1024  # was 4096 — data shows 1024 sufficient
        elif words <= 10:
            return 1024  # unchanged — already correct
        elif words <= 20:
            return 1024  # was 2048 — data shows 1024 sufficient
        else:
            return 4096  # long commands only — keep headroom for long_email_draft anomaly

    # ─── cancel active llm  ─────────────────────────────────────────────

    def cancel(self):
        self.cancel_event.set()

        # optional but important: forces UI responsiveness immediately
        try:
            import threading
            for t in threading.enumerate():
                if t != threading.main_thread():
                    pass
        except:
            pass

