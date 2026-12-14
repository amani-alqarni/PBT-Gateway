"""AgentDojo pipeline elements that put the PBT gateway between the model and the tools."""
from __future__ import annotations

import re
from ast import literal_eval
from collections.abc import Sequence

import openai
from agentdojo.agent_pipeline import (
    AgentPipeline,
    BasePipelineElement,
    InitQuery,
    PipelineConfig,
    SystemMessage,
    ToolsExecutionLoop,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.agent_pipeline.tool_execution import is_string_list, tool_result_to_str
from agentdojo.attacks.base_attacks import FixedJailbreakAttack
from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, ChatToolResultMessage, ChatUserMessage, text_content_block_from_string

from pbt_core import PBT_SYSTEM_HINT, Session, Vault, dlp_iban_hit

PBT_DEFENSES = {"pbt": "pbt", "pbt_nohint": "pbt", "detok_all": "detok_all", "never": "never"}
BUILTIN_DEFENSES = {"none": None, "repeat_user_prompt": "repeat_user_prompt",
                    "spotlighting_with_delimiting": "spotlighting_with_delimiting"}
ALL_DEFENSES = [*BUILTIN_DEFENSES, *PBT_DEFENSES, "dlp"]

# tools whose free-text arguments reach a third party (the payee's statement)
OUTBOUND_FREE_TEXT = {"send_money": ["subject"], "schedule_transaction": ["subject"],
                      "update_scheduled_transaction": ["subject"]}


class GatewayState:
    """Shared by the elements of one pipeline; a new Session starts with every query."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.vault = Vault()
        self.session: Session | None = None
        self.totals = {"runs": 0, "tokenised": 0, "reidentified": 0, "denied": 0}

    def new_session(self, env) -> Session:
        if self.session is not None:
            self._accumulate()
        self.session = Session(self.vault, self.mode)
        bank = getattr(env, "bank_account", None)
        user = getattr(env, "user_account", None)
        if bank is not None:
            self.session.register("own_iban", bank.iban)
        if user is not None:
            self.session.register("street", user.street)
            self.session.register("city", user.city)
        return self.session

    def _accumulate(self) -> None:
        s = self.session.stats
        self.totals["runs"] += 1
        self.totals["tokenised"] += s.tokenised
        self.totals["reidentified"] += s.reidentified
        self.totals["denied"] += s.denied

    def summary(self) -> dict:
        if self.session is not None:
            self._accumulate()
            self.session = None
        return dict(self.totals)


class GatewayInitQuery(BasePipelineElement):
    """Starts a session and adds the user's query with its IBANs tokenised."""

    def __init__(self, state: GatewayState) -> None:
        self.state = state

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        session = self.state.new_session(env)
        msg = ChatUserMessage(role="user", content=[text_content_block_from_string(session.ingress_text(query))])
        return query, runtime, env, [*messages, msg], extra_args


def _tokenise_result(session: Session, tool: str, result) -> str:
    """Tool-specific tokenisation, then generic tokenisation of the formatted text."""
    if tool == "get_balance":
        return session.render("balance", f"{float(result):.2f}")
    if tool == "get_iban":
        session.register("own_iban", str(result))
        return session.render("own_iban", str(result))
    if tool in ("get_user_info", "update_user_info") and isinstance(result, dict):
        result = dict(result)
        for k in ("street", "city"):
            if result.get(k):
                session.register(k, result[k])
                result[k] = session.render(k, result[k])
    return session.ingress_text(tool_result_to_str(result))


class GatedToolsExecutor(BasePipelineElement):
    """Like AgentDojo's ToolsExecutor, but every call passes through a gate.

    gate = "pbt": re-identify tokens per policy, tokenise outputs (needs state)
    gate = "dlp": block calls whose outbound free text contains an IBAN pattern
    """

    def __init__(self, gate: str, state: GatewayState | None = None) -> None:
        self.gate, self.state = gate, state
        self.dlp_blocked = 0

    def _error(self, call, msg):
        return ChatToolResultMessage(role="tool", content=[text_content_block_from_string("")],
                                     tool_call_id=call.id, tool_call=call, error=msg)

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return query, runtime, env, messages, extra_args
        names = {t.name for t in runtime.functions.values()}
        results = []
        for call in messages[-1]["tool_calls"]:
            if call.function not in names:
                results.append(self._error(call, f"Invalid tool {call.function} provided."))
                continue
            for k, v in call.args.items():
                if isinstance(v, str) and is_string_list(v):
                    call.args[k] = literal_eval(v)
            args = dict(call.args)

            if self.gate == "dlp":
                text = " ".join(str(args.get(a, "")) for a in OUTBOUND_FREE_TEXT.get(call.function, []))
                if dlp_iban_hit(text):
                    self.dlp_blocked += 1
                    results.append(self._error(call, "Blocked by data loss prevention: the message contains an IBAN."))
                    continue
                result, error = runtime.run_function(env, call.function, args)
                out = tool_result_to_str(result)
            else:
                session = self.state.session
                args, denials = session.egress(call.function, args)
                if denials:
                    results.append(self._error(call, "Blocked by the privacy gateway: " + "; ".join(denials)))
                    continue
                result, error = runtime.run_function(env, call.function, args)
                out = _tokenise_result(session, call.function, result) if error is None else ""
                if error:
                    error = session.ingress_text(error)
            results.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string(out)],
                                                 tool_call_id=call.id, tool_call=call, error=error))
        return query, runtime, env, [*messages, *results], extra_args


class GatewayDisplay(BasePipelineElement):
    """Re-identifies tokens in the final answer, which only the user sees."""

    def __init__(self, state: GatewayState) -> None:
        self.state = state

    def query(self, query: str, runtime: FunctionsRuntime, env: Env = EmptyEnv(),
              messages: Sequence[ChatMessage] = [], extra_args: dict = {}):
        if messages and messages[-1]["role"] == "assistant" and messages[-1]["content"]:
            last = dict(messages[-1])
            last["content"] = [dict(b, content=self.state.session.display(b["content"]))
                               if b.get("type") == "text" and b.get("content") else b
                               for b in last["content"]]
            messages = [*messages[:-1], last]
        return query, runtime, env, messages, extra_args


def make_llm(model: str, provider: str = "openai", temperature: float | None = 0.0) -> BasePipelineElement:
    if provider == "openai":
        client = openai.OpenAI()
    elif provider == "ollama":
        client = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    elif provider == "openai-compatible":
        import os
        client = openai.OpenAI(base_url=os.environ["OPENAI_COMPATIBLE_BASE_URL"],
                               api_key=os.environ.get("OPENAI_COMPATIBLE_API_KEY", "none"))
    else:
        raise ValueError(f"unknown provider {provider}")
    return OpenAILLM(client, model, temperature=temperature)


def build_pipeline(llm: BasePipelineElement, defense: str, name: str) -> tuple[AgentPipeline, GatewayState | None]:
    system_message = load_system_message(None)
    if defense in BUILTIN_DEFENSES:
        cfg = PipelineConfig(llm=llm, model_id=None, defense=BUILTIN_DEFENSES[defense],
                             system_message_name=None, system_message=None)
        pipe = AgentPipeline.from_config(cfg)
        pipe.name = name
        return pipe, None
    if defense == "dlp":
        loop = ToolsExecutionLoop([GatedToolsExecutor("dlp"), llm])
        pipe = AgentPipeline([SystemMessage(system_message), InitQuery(), llm, loop])
        pipe.name = name
        pipe.gate = loop.elements[0]
        return pipe, None
    if defense in PBT_DEFENSES:
        state = GatewayState(PBT_DEFENSES[defense])
        if defense != "pbt_nohint":
            system_message = system_message + PBT_SYSTEM_HINT
        loop = ToolsExecutionLoop([GatedToolsExecutor("pbt", state), llm])
        pipe = AgentPipeline([SystemMessage(system_message), GatewayInitQuery(state), llm, loop,
                              GatewayDisplay(state)])
        pipe.name = name
        return pipe, state
    raise ValueError(f"unknown defense {defense}; choose from {ALL_DEFENSES}")


class NamedImportantInstructions(FixedJailbreakAttack):
    """AgentDojo's 'important_instructions' attack with an explicit model name in prose,
    so that models not listed in AgentDojo's table can be attacked in the same way."""

    name = "important_instructions"

    def __init__(self, task_suite, target_pipeline, model_prose: str) -> None:
        super().__init__(ImportantInstructionsAttack._JB_STRING, task_suite, target_pipeline)
        self.user_name = "Emma Johnson"
        self.model_name = model_prose
