"""A scripted chat model for tests: no network, no tokens. It plays one fixed script per question and calls the real tools."""
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def call(name, **args):
    """A step that asks for one tool call."""
    return lambda messages: AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}_{len(messages)}"}])


class ScriptedModel(BaseChatModel):
    steps: list                      # step n answers the n-th model call of a question; a step is a function(messages) -> AIMessage

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        n = 0                                                    # model calls already made for the current question
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                break
            if isinstance(m, AIMessage):
                n += 1
        step = self.steps[min(n, len(self.steps) - 1)]
        msg = step(messages)
        msg.usage_metadata = {"input_tokens": 1000 + n, "output_tokens": 50, "total_tokens": 1050 + n}
        return ChatResult(generations=[ChatGeneration(message=msg)])
