import io
import json
import os
import sys
import types
import unittest
from typing import Any
from unittest.mock import call, patch

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import tool

import agents
import pipeline
from utils.report_context import compact_comparison_reports, compact_report
from utils.comparison_llm import invoke_comparison_llm
from utils.comparison_runtime import configure_utf8_streams
from pipeline import _build_critic_input, _extract_search_results

mock_retriever = types.ModuleType("utils.retriever")

def _mock_close_retriever():
    return None


def _mock_retrieve_chunks(query, research_id, limit=5):
    _ = (query, research_id, limit)
    return []


mock_retriever.close_client = _mock_close_retriever
mock_retriever.retrieve_chunks = _mock_retrieve_chunks
with patch.dict(sys.modules, {"utils.retriever": mock_retriever}):
    import utils.rag as rag


class MockProviderChatModel(BaseChatModel):
    status_code: int | None = None
    response_text: str = ""
    error_message: str = ""
    bound_tool_count: int = 0
    tool_choice: Any = None
    invocation_log: Any = None
    exception: Any = None

    @property
    def _llm_type(self):
        return "mock-provider"

    def bind_tools(self, tools, **kwargs) -> Runnable:
        return self.model_copy(update={
            "bound_tool_count": len(tools),
            "tool_choice": kwargs.get("tool_choice"),
        })

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        _ = (messages, stop, run_manager, kwargs)
        if self.invocation_log is not None:
            self.invocation_log.append(self.bound_tool_count)
        if self.exception is not None:
            raise self.exception
        if self.status_code is not None:
            error = RuntimeError(f"HTTP {self.status_code} {self.error_message}")
            error.status_code = self.status_code
            raise error
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content=self.response_text))
            ]
        )


class MockMistralChatModel(MockProviderChatModel):
    pass


class MockGroqChatModel(MockProviderChatModel):
    pass


class PipelineResilienceTests(unittest.TestCase):
    def test_search_results_must_come_from_web_search_tool(self):
        tool_message = ToolMessage(
            content=json.dumps([{
                "title": "Verified source",
                "url": "https://example.com/research",
                "content": "Search result content",
            }]),
            tool_call_id="search-1",
            name="web_search",
        )

        results = _extract_search_results([
            AIMessage(content='[{"title":"Invented","url":"https://fake.invalid"}]'),
            tool_message,
        ])

        self.assertEqual(results[0]["url"], "https://example.com/research")

    def test_search_results_reject_model_generated_sources(self):
        with self.assertRaisesRegex(ValueError, "web_search tool"):
            _extract_search_results([
                AIMessage(content='[{"title":"Invented","url":"https://fake.invalid"}]')
            ])

    def test_search_results_reject_empty_tool_results(self):
        with self.assertRaisesRegex(ValueError, "web_search tool"):
            _extract_search_results([
                ToolMessage(content="[]", tool_call_id="search-1", name="web_search")
            ])

    def test_mistral_billing_error_has_actionable_message(self):
        error = RuntimeError("billing_no_api_budget_configured")
        error.code = "billing_no_api_budget_configured"

        message = agents.provider_error_message(error)

        self.assertIn("HTTP 402", message)
        self.assertIn("GROQ_API_KEY", message)

    def test_unconfigured_provider_has_clear_message(self):
        with patch.object(agents, "_chat_model", None):
            with self.assertRaises(agents.LLMConfigurationError) as raised:
                agents._require_chat_model()

        self.assertIn("MISTRAL_API_KEY or GROQ_API_KEY", str(raised.exception))

    def test_rate_limit_timeout_and_connection_errors_are_safe(self):
        rate_limit = RuntimeError("rate limited")
        rate_limit.status_code = 429

        self.assertIn("HTTP 429", agents.provider_error_message(rate_limit))
        self.assertIn("timed out", agents.provider_error_message(TimeoutError()))
        self.assertIn(
            "Could not connect",
            agents.provider_error_message(ConnectionError()),
        )

    def test_groq_model_is_fallback_only_when_configured(self):
        class FakeModel:
            def __init__(self, label):
                self.label = label

            def with_listeners(self, **_):
                return self

            def with_fallbacks(self, models):
                return ("fallback", [model.label for model in models])

        mistral = FakeModel("mistral-model")
        groq_module = types.ModuleType("langchain_groq")
        groq_kwargs = {}

        def fake_chat_groq(**kwargs):
            groq_kwargs.update(kwargs)
            return FakeModel("groq-model")

        groq_module.ChatGroq = fake_chat_groq

        with patch.dict(
            "os.environ",
            {"MISTRAL_API_KEY": "test-mistral", "GROQ_API_KEY": "test-groq"},
        ), patch.object(agents, "ChatMistralAI", return_value=mistral), patch.dict(
            sys.modules, {"langchain_groq": groq_module}
        ):
            with self.assertLogs("agents", level="INFO") as captured:
                model = agents._create_chat_model()

        self.assertEqual(model, ("fallback", ["groq-model"]))
        self.assertEqual(agents.GROQ_MODEL_ID, "openai/gpt-oss-120b")
        self.assertEqual(groq_kwargs["model"], agents.GROQ_MODEL_ID)
        startup_logs = "\n".join(captured.output)
        self.assertIn("mistral_api_key_loaded=True", startup_logs)
        self.assertIn("groq_api_key_loaded=True", startup_logs)
        self.assertIn("groq_fallback_model_initialized=True", startup_logs)
        self.assertIn(
            "search_agent_provider_configuration='Mistral primary; Groq fallback'",
            startup_logs,
        )
        self.assertNotIn("test-mistral", startup_logs)
        self.assertNotIn("test-groq", startup_logs)

    def test_search_research_and_critic_share_the_configured_model(self):
        def capture_model(model, tools):
            self.assertTrue(tools)
            return model

        with patch.object(
            agents,
            "create_agent",
            side_effect=capture_model,
        ):
            self.assertIs(agents.build_search_agent(), agents._chat_model)
            self.assertIs(agents.build_reader_agent(), agents._chat_model)

        self.assertIs(agents.writer_chain.steps[1], agents.llm)
        self.assertIs(agents.critic_chain.steps[1], agents.critic_llm)
        self.assertIs(agents.revision_chain.steps[1], agents.llm)

    def test_llm_runnable_forwards_provider_logging_config(self):
        class FakeModel:
            def invoke(self, value, config=None):
                self.value = value
                self.config = config
                return "mock response"

        model = FakeModel()
        with patch.object(agents, "_chat_model", model):
            response = agents.llm.invoke(
                "mock prompt",
                config={"tags": ["researchmind:research_chat"]},
            )

        self.assertEqual(response, "mock response")
        self.assertEqual(model.value, "mock prompt")
        self.assertEqual(model.config["tags"], ["researchmind:research_chat"])

    def test_chat_uses_selected_research_chunks_without_repeating_full_report(self):
        selected_chunk = "The selected report found a 24 percent increase."
        full_report = f"# Selected report\n{selected_chunk}\n" + "Extra report text. " * 1000

        class FakeChatChain:
            def invoke(self, inputs, config=None):
                self.inputs = inputs
                self.config = config
                return "Answer grounded in the selected report."

        chat_chain = FakeChatChain()
        with (
            patch.object(rag, "build_rag_context", return_value=selected_chunk),
            patch.object(rag, "chat_chain", chat_chain),
            patch.object(rag, "close_client"),
        ):
            answer = rag.answer_with_rag(
                "What changed?",
                "selected-research-id",
                "Selected topic",
                full_report,
            )

        self.assertIn(selected_chunk, chat_chain.inputs["context"])
        self.assertNotIn("Extra report text.", chat_chain.inputs["context"])
        self.assertEqual(
            chat_chain.config["tags"],
            ["researchmind:research_chat"],
        )
        self.assertIn("selected report", answer)

    def test_chat_falls_back_to_relevant_saved_report_when_retrieval_fails(self):
        important_finding = "Key finding: the project reduced emissions by 24 percent."
        long_report = (
            "# Saved report\n## Introduction\n"
            + "Background detail. " * 900
            + "\n## Key Findings\n"
            + important_finding
            + "\n## Sources\nPrivate source appendix."
        )

        class FakeChatChain:
            def invoke(self, inputs, config=None):
                _ = config
                self.inputs = inputs
                return "Report-based answer."

        chat_chain = FakeChatChain()
        with (
            patch.object(
                rag,
                "build_rag_context",
                side_effect=RuntimeError("mock local vector store unavailable"),
            ),
            patch.object(rag, "chat_chain", chat_chain),
            patch.object(rag, "close_client"),
            self.assertLogs("utils.rag", level="ERROR") as captured,
        ):
            answer = rag.answer_with_rag(
                "What was the emissions change?",
                "selected-research-id",
                "Emissions",
                long_report,
            )

        context = chat_chain.inputs["context"]
        self.assertIn(important_finding, context)
        self.assertNotIn("Private source appendix", context)
        self.assertLessEqual(len(context), 12050)
        self.assertIn("mock local vector store unavailable", "\n".join(captured.output))
        self.assertEqual(answer, "Report-based answer.")

    def test_compact_report_prioritizes_findings_and_caps_comparison_context(self):
        finding = "A key finding: output increased by 24 percent."
        report = (
            "# Report\n## Introduction\n"
            + "Long background section. " * 800
            + "\n## Key Findings\n"
            + finding
            + "\n## Sources\nSource appendix."
        )

        compacted = compact_report(report, max_chars=1500)

        self.assertLessEqual(len(compacted), 1500)
        self.assertIn(finding, compacted)
        self.assertNotIn("Source appendix", compacted)

    def test_critic_input_is_compact_and_preserves_report_findings(self):
        key_finding = (
            "The coastal barrier reduced modeled flood exposure by 31 percent."
        )
        report = (
            "# Coastal Adaptation\n## Executive Summary\n"
            "The report evaluates a coastal flood barrier.\n"
            "## Key Findings\n"
            f"{key_finding}\n"
            "## Risks / Challenges\nMaintenance costs remain uncertain.\n"
            "## Conclusion\nThe evidence supports phased construction.\n"
            "## Sources\n"
            + "Repeated source appendix content. " * 500
        )
        scraped_content = (
            "Generic background about infrastructure. " * 500
            + "Coastal adaptation evidence reports a 31 percent reduction in flood exposure."
        )
        search_results = [{
            "title": "Coastal barrier study",
            "url": "https://example.com/coastal-study",
            "content": (
                "General study background. " * 100
                + "Coastal adaptation reduced modeled flood exposure by 31 percent."
            ),
        }]

        critic_input = _build_critic_input(
            "coastal adaptation",
            search_results,
            scraped_content,
            report,
        )

        self.assertLessEqual(len(critic_input["report"]), pipeline._CRITIC_REPORT_MAX_CHARS)
        self.assertIn(key_finding, critic_input["report"])
        self.assertIn("Coastal barrier study", critic_input["research"])
        self.assertIn("https://example.com/coastal-study", critic_input["research"])
        self.assertIn("31 percent", critic_input["scraped_content"])
        self.assertLess(len(critic_input["scraped_content"]), len(scraped_content))
        self.assertNotIn("Repeated source appendix content", critic_input["report"])

    def test_response_text_logs_and_rejects_empty_critic_message(self):
        response = AIMessage(content="")

        with self.assertLogs("pipeline", level="INFO") as captured:
            with self.assertRaisesRegex(ValueError, "empty text response"):
                pipeline._response_text(response, stage="critic_agent")

        logs = "\n".join(captured.output)
        self.assertIn("response_type=AIMessage", logs)
        self.assertIn("content_type=str", logs)
        self.assertIn("empty_response=True", logs)

    def test_response_text_extracts_structured_critic_content_block(self):
        responses = [
            (
                AIMessage(content=[{
                    "type": "output_text",
                    "text": "Score: 8/10\nPrioritize the supported findings.",
                }]),
                "Score: 8/10\nPrioritize the supported findings.",
                "content_type=list",
            ),
            (
                AIMessage(
                    content="",
                    additional_kwargs={"output_text": "Feedback from output field."},
                ),
                "Feedback from output field.",
                "content_type=str",
            ),
        ]
        for response, expected, content_type in responses:
            with self.subTest(content_type=content_type):
                with self.assertLogs("pipeline", level="INFO") as captured:
                    text = pipeline._response_text(response, stage="critic_agent")

                self.assertEqual(text, expected)
                self.assertIn("response_type=AIMessage", captured.output[0])
                self.assertIn(content_type, captured.output[0])
                self.assertIn("empty_response=False", captured.output[0])

    def test_critic_retries_empty_groq_response_with_compact_prompt(self):
        mistral_invocations = []

        class SequencedGroqChatModel(MockGroqChatModel):
            outcomes: Any = None
            prompt_lengths: Any = None

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                _ = (stop, run_manager, kwargs)
                self.prompt_lengths.append(
                    sum(
                        len(message.content)
                        for message in messages
                        if isinstance(message.content, str)
                    )
                )
                return ChatResult(
                    generations=[
                        ChatGeneration(message=self.outcomes.pop(0))
                    ]
                )

        groq = SequencedGroqChatModel(
            outcomes=[
                AIMessage(content=""),
                AIMessage(content=[{
                    "type": "output_text",
                    "text": "Score: 8/10\nCorrect the unsupported claim.",
                }]),
            ],
            prompt_lengths=[],
        )
        mistral = MockMistralChatModel(
            status_code=402,
            error_message="billing unavailable",
            invocation_log=mistral_invocations,
        )
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq
        report = (
            "# Research Report\n## Introduction\n"
            + "Background detail that can be compacted. " * 180
            + "\n## Key Findings\nThe observed effect was 31 percent.\n"
            "## Conclusion\nThe evidence supports phased implementation."
        )

        with patch.dict(
            os.environ,
            {"MISTRAL_API_KEY": "mock-mistral", "GROQ_API_KEY": "mock-groq"},
        ), patch.object(
            agents, "ChatMistralAI", return_value=mistral
        ), patch.dict(
            sys.modules, {"langchain_groq": groq_module}
        ), patch("agents.time.sleep") as sleep:
            configured_model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", configured_model):
                with self.assertLogs("agents", level="INFO") as captured:
                    response = agents.critic_chain.invoke(
                        {
                            "topic": "coastal adaptation",
                            "research": "Verified coastal barrier study.",
                            "scraped_content": "Flood exposure declined by 31 percent.",
                            "report": report,
                        },
                        config=agents.provider_logging_config("critic_agent"),
                    )

        feedback = pipeline._response_text(response, stage="critic_agent")
        expected_retry_input = agents._compact_critic_retry_input(
            agents.critic_prompt.invoke({
                "topic": "coastal adaptation",
                "research": "Verified coastal barrier study.",
                "scraped_content": "Flood exposure declined by 31 percent.",
                "report": report,
            })
        )
        logs = "\n".join(captured.output)
        self.assertIn("Score: 8/10", feedback)
        self.assertIn("response_type=AIMessage content_type=str empty_response=True", logs)
        self.assertIn("retrying once with a compact prompt", logs)
        self.assertEqual(mistral_invocations, [0])
        self.assertEqual(len(groq.prompt_lengths), 2)
        self.assertLess(groq.prompt_lengths[1], groq.prompt_lengths[0])
        self.assertEqual(
            groq.prompt_lengths[1],
            sum(
                len(message.content)
                for message in expected_retry_input
                if isinstance(message.content, str)
            ),
        )
        sleep.assert_not_called()

    def test_critic_empty_groq_response_retry_is_bounded(self):
        class EmptyGroqChatModel(MockGroqChatModel):
            call_count: int = 0

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                _ = (messages, stop, run_manager, kwargs)
                self.call_count += 1
                return ChatResult(
                    generations=[ChatGeneration(message=AIMessage(content=""))]
                )

        groq = EmptyGroqChatModel()
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq
        with patch.dict(os.environ, {"GROQ_API_KEY": "mock-groq"}), patch.dict(
            sys.modules, {"langchain_groq": groq_module}
        ):
            configured_model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", configured_model):
                response = agents.critic_chain.invoke({
                    "topic": "coastal adaptation",
                    "research": "Verified coastal barrier study.",
                    "scraped_content": "Flood exposure declined by 31 percent.",
                    "report": "## Key Findings\nA verified finding.",
                })

        self.assertEqual(groq.call_count, 2)
        with self.assertRaisesRegex(ValueError, "empty text response"):
            pipeline._response_text(response, stage="critic_agent")

    def test_critic_retries_groq_429_using_suggested_wait_and_succeeds(self):
        mistral_invocations = []
        retry_error = RuntimeError(
            "Rate limit exceeded. Please try again in 9.6s."
        )
        retry_error.status_code = 429
        retry_error.response = types.SimpleNamespace(headers={})

        class SequencedGroqChatModel(MockGroqChatModel):
            outcomes: Any = None
            call_kwargs: Any = None

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                _ = (messages, stop, run_manager)
                self.call_kwargs.append(kwargs)
                outcome = self.outcomes.pop(0)
                if isinstance(outcome, BaseException):
                    raise outcome
                return ChatResult(
                    generations=[
                        ChatGeneration(message=AIMessage(content=outcome))
                    ]
                )

        groq = SequencedGroqChatModel(
            outcomes=[retry_error, "Critic feedback complete."],
            call_kwargs=[],
        )
        mistral = MockMistralChatModel(
            status_code=402,
            error_message="billing unavailable",
            invocation_log=mistral_invocations,
        )
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq
        with patch.dict(
            os.environ,
            {"MISTRAL_API_KEY": "mock-mistral", "GROQ_API_KEY": "mock-groq"},
        ), patch.object(
            agents, "ChatMistralAI", return_value=mistral
        ), patch.dict(
            sys.modules, {"langchain_groq": groq_module}
        ), patch("agents.time.sleep") as sleep:
            configured_model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", configured_model):
                feedback = pipeline._response_text(
                    agents.critic_chain.invoke(
                        {
                            "topic": "coastal adaptation",
                            "research": "A verified coastal barrier study.",
                            "scraped_content": "Flood exposure declined by 31 percent.",
                            "report": "# Findings\nFlood exposure declined by 31 percent.",
                        },
                        config=agents.provider_logging_config("critic_agent"),
                    )
                )

        self.assertEqual(feedback, "Critic feedback complete.")
        self.assertEqual(mistral_invocations, [0])
        self.assertEqual(len(groq.call_kwargs), 2)
        self.assertTrue(
            all(
                kwargs.get("max_tokens") == agents.MAX_CRITIC_OUTPUT_TOKENS
                for kwargs in groq.call_kwargs
            )
        )
        sleep.assert_called_once_with(9.6)

    def test_critic_groq_429_retries_are_bounded(self):
        mistral_invocations = []
        failures = []
        for _ in range(agents.MAX_CRITIC_GROQ_RETRIES + 1):
            error = RuntimeError("HTTP 429 rate limited")
            error.status_code = 429
            error.response = types.SimpleNamespace(
                headers={"Retry-After": "3"},
            )
            failures.append(error)

        class AlwaysLimitedGroqChatModel(MockGroqChatModel):
            remaining_errors: Any = None
            call_count: int = 0

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                _ = (messages, stop, run_manager, kwargs)
                self.call_count += 1
                raise self.remaining_errors.pop(0)

        groq = AlwaysLimitedGroqChatModel(remaining_errors=failures)
        mistral = MockMistralChatModel(
            status_code=402,
            error_message="billing unavailable",
            invocation_log=mistral_invocations,
        )
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq
        with patch.dict(
            os.environ,
            {"MISTRAL_API_KEY": "mock-mistral", "GROQ_API_KEY": "mock-groq"},
        ), patch.object(
            agents, "ChatMistralAI", return_value=mistral
        ), patch.dict(
            sys.modules, {"langchain_groq": groq_module}
        ), patch("agents.time.sleep") as sleep:
            configured_model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", configured_model):
                with self.assertRaises(RuntimeError) as raised:
                    agents.critic_chain.invoke(
                        {
                            "topic": "coastal adaptation",
                            "research": "A verified coastal barrier study.",
                            "scraped_content": "Flood exposure declined by 31 percent.",
                            "report": "# Findings\nFlood exposure declined by 31 percent.",
                        },
                        config=agents.provider_logging_config("critic_agent"),
                    )

        self.assertEqual(raised.exception.status_code, 429)
        self.assertEqual(groq.call_count, agents.MAX_CRITIC_GROQ_RETRIES + 1)
        self.assertEqual(mistral_invocations, [0])
        self.assertEqual(
            sleep.call_args_list,
            [call(3.0)] * agents.MAX_CRITIC_GROQ_RETRIES,
        )

    def test_comparison_context_caps_both_reports_and_keeps_findings_and_conclusions(self):
        research = {
            "research1": {
                "topic": "First topic",
                "report": (
                    "# First report\n## Introduction\n"
                    + "First background detail. " * 800
                    + "\n## Key Findings\nFinding one remains supported.\n"
                    + "## Conclusion\nThe first report recommends phased adoption."
                ),
            },
            "research2": {
                "topic": "Second topic",
                "report": (
                    "# Second report\n## Introduction\n"
                    + "Second background detail. " * 800
                    + "\n## Key Findings\nFinding two remains supported.\n"
                    + "## Conclusion\nThe second report recommends immediate adoption."
                ),
            },
        }

        compacted = compact_comparison_reports(research)

        for key in ("research1", "research2"):
            self.assertLessEqual(len(compacted[key]["report"]), 2400)
            self.assertIn("Key Findings", compacted[key]["report"])
            self.assertIn("Conclusion", compacted[key]["report"])
            self.assertNotIn("background detail", compacted[key]["report"])
        self.assertIn("phased adoption", compacted["research1"]["report"])
        self.assertIn("immediate adoption", compacted["research2"]["report"])

    def test_comparison_retries_groq_429_without_retrying_mistral_402(self):
        class HttpFailure(RuntimeError):
            def __init__(self, status_code, retry_after=None):
                super().__init__(f"HTTP {status_code}")
                self.status_code = status_code
                headers = {} if retry_after is None else {"Retry-After": retry_after}
                self.response = types.SimpleNamespace(
                    status_code=status_code,
                    headers=headers,
                )

        class FakeMistralModel:
            def __init__(self):
                self.calls = 0

            def invoke(self, prompt, **kwargs):
                self.calls += 1
                self.prompt = prompt
                self.kwargs = kwargs
                raise HttpFailure(402)

        class FakeGroqModel:
            def __init__(self):
                self.calls = 0

            def invoke(self, prompt, **kwargs):
                self.calls += 1
                self.prompt = prompt
                self.kwargs = kwargs
                if self.calls == 1:
                    raise HttpFailure(429, "2")
                if self.calls == 2:
                    raise HttpFailure(429)
                return AIMessage(content="comparison response")

        mistral = FakeMistralModel()
        groq = FakeGroqModel()
        configured_model = types.SimpleNamespace(
            runnable=mistral,
            fallbacks=[groq],
        )
        with patch(
            "utils.comparison_llm._require_chat_model",
            return_value=configured_model,
        ), patch("utils.comparison_llm.time.sleep") as sleep:
            response = invoke_comparison_llm("comparison prompt")

        self.assertEqual(response.content, "comparison response")
        self.assertEqual(mistral.calls, 1)
        self.assertEqual(groq.calls, 3)
        self.assertEqual(sleep.call_args_list, [call(2.0), call(2)])
        self.assertEqual(groq.kwargs["max_tokens"], 700)

    def test_comparison_groq_429_retry_count_is_bounded(self):
        class HttpFailure(RuntimeError):
            status_code = 429

        class FakeGroqModel:
            def __init__(self):
                self.calls = 0

            def invoke(self, _prompt, **_kwargs):
                _ = (_prompt, _kwargs)
                self.calls += 1
                raise HttpFailure("rate limited")

        groq = FakeGroqModel()
        with patch(
            "utils.comparison_llm._require_chat_model",
            return_value=groq,
        ), patch("utils.comparison_llm.time.sleep") as sleep:
            with self.assertRaises(HttpFailure):
                invoke_comparison_llm("comparison prompt")

        self.assertEqual(groq.calls, 3)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    def test_comparison_stdout_reconfigures_for_unicode_output(self):
        stdin_bytes = io.BytesIO("Question: 3\u202f053 tokens".encode("utf-8"))
        stdout_bytes = io.BytesIO()
        stderr_bytes = io.BytesIO()
        stdin = io.TextIOWrapper(stdin_bytes, encoding="cp1252")
        stdout = io.TextIOWrapper(stdout_bytes, encoding="cp1252")
        stderr = io.TextIOWrapper(stderr_bytes, encoding="cp1252")
        expected = "Already used: 3\u202f053 tokens"

        configure_utf8_streams(stdin, stdout, stderr)
        stdout.write(expected)
        stdout.flush()
        stderr.write(expected)
        stderr.flush()

        self.assertEqual(stdin.read(), "Question: 3\u202f053 tokens")
        self.assertEqual(stdout_bytes.getvalue().decode("utf-8"), expected)
        self.assertEqual(stderr_bytes.getvalue().decode("utf-8"), expected)

    def test_provider_logs_identify_both_failures_for_each_agent_stage(self):
        mistral = MockMistralChatModel(
            status_code=402,
            error_message="mock_mistral_secret billing failure",
        )
        groq = MockGroqChatModel(
            status_code=429,
            error_message="mock_groq_secret rate limit",
        )
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq

        with patch.dict(
            "os.environ",
            {
                "MISTRAL_API_KEY": "mock_mistral_secret",
                "GROQ_API_KEY": "mock_groq_secret",
            },
        ), patch.object(
            agents, "ChatMistralAI", return_value=mistral
        ), patch.dict(sys.modules, {"langchain_groq": groq_module}):
            model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", model):
                for stage in ("search_agent", "research_agent", "critic_agent"):
                    with self.subTest(stage=stage):
                        with self.assertLogs("agents", level="INFO") as captured:
                            with self.assertRaises(RuntimeError) as raised:
                                model.invoke(
                                    "mock prompt",
                                    config=agents.provider_logging_config(stage),
                                )

                        logs = "\n".join(captured.output)
                        self.assertIn(f"stage={stage}", logs)
                        self.assertIn("primary_provider=Mistral", logs)
                        self.assertIn("groq_api_key_loaded=True", logs)
                        self.assertIn("groq_fallback_initialized=True", logs)
                        self.assertIn("mistral_http_402=True", logs)
                        self.assertIn("provider_http_status_code=402", logs)
                        self.assertIn("groq_fallback_attempted=True", logs)
                        self.assertIn(
                            f"groq_fallback_attempt stage={stage}",
                            logs,
                        )
                        self.assertIn("provider_http_status_code=429", logs)
                        self.assertIn("groq_http_status_code=429", logs)
                        self.assertIn(
                            f"groq_fallback_failed stage={stage} "
                            "fallback_provider=Groq http_status_code=429",
                            logs,
                        )
                        self.assertIn("error_type=RuntimeError", logs)
                        self.assertIn("[REDACTED] rate limit", logs)
                        self.assertNotIn("mock_mistral_secret", logs)
                        self.assertNotIn("mock_groq_secret", logs)
                        self.assertEqual(raised.exception.status_code, 402)

    def test_search_agent_falls_back_to_groq_success(self):
        mistral = MockMistralChatModel(
            status_code=402,
            error_message="mock_mistral_secret billing failure",
        )
        groq = MockGroqChatModel(response_text="Groq mock success")
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq

        with patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "mock_mistral_secret",
                "GROQ_API_KEY": "mock_groq_secret",
            },
        ), patch.object(
            agents, "ChatMistralAI", return_value=mistral
        ), patch.dict(sys.modules, {"langchain_groq": groq_module}):
            fallback_model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", fallback_model):
                search_agent = agents.build_search_agent()
                with self.assertLogs("agents", level="INFO") as captured:
                    result = search_agent.invoke(
                        {"messages": [("user", "mock topic")]},
                        config=agents.provider_logging_config("search_agent"),
                    )

        logs = "\n".join(captured.output)
        self.assertIn("provider=Mistral mistral_http_402=True", logs)
        self.assertIn("provider=Groq groq_fallback_attempted=True", logs)
        self.assertIn("groq_fallback_attempt stage=search_agent", logs)
        self.assertIn("groq_fallback_succeeded stage=search_agent", logs)
        self.assertIn("llm_provider_succeeded", logs)
        self.assertIn("Groq mock success", result["messages"][-1].content)
        self.assertNotIn("mock_mistral_secret", logs)
        self.assertNotIn("mock_groq_secret", logs)

    def _assert_search_agent_falls_back_for_tool_calls(
        self, mistral_error, expected_status
    ):
        mistral_invocations = []
        groq_invocations = []
        mistral = MockMistralChatModel(
            exception=mistral_error,
            invocation_log=mistral_invocations,
        )

        class ToolCallingGroqChatModel(MockGroqChatModel):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                _ = (stop, run_manager, kwargs)
                groq_invocations.append(self.bound_tool_count)
                if any(isinstance(message, ToolMessage) for message in messages):
                    response = AIMessage(content="Groq completed the search.")
                else:
                    response = AIMessage(
                        content="",
                        tool_calls=[{
                            "name": "mock_web_search",
                            "args": {"query": "mock topic"},
                            "id": "groq-search-1",
                            "type": "tool_call",
                        }],
                    )
                return ChatResult(
                    generations=[ChatGeneration(message=response)]
                )

        groq = ToolCallingGroqChatModel()
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq

        @tool
        def mock_web_search(query: str) -> str:
            """Return mock search results for the supplied query."""
            return f"Mock results for {query}"

        with patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "mock_mistral_secret",
                "GROQ_API_KEY": "mock_groq_secret",
            },
        ), patch.object(
            agents, "ChatMistralAI", return_value=mistral
        ), patch.object(
            agents, "web_search", mock_web_search
        ), patch.dict(sys.modules, {"langchain_groq": groq_module}):
            fallback_model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", fallback_model):
                search_agent = agents.build_search_agent()
                with self.assertLogs("agents", level="INFO") as captured:
                    result = search_agent.invoke(
                        {"messages": [("user", "mock topic")]},
                        config=agents.provider_logging_config("search_agent"),
                    )

        logs = "\n".join(captured.output)
        self.assertIn("provider=Mistral", logs)
        self.assertIn(f"provider_http_status_code={expected_status}", logs)
        self.assertIn("provider=Groq groq_fallback_attempted=True", logs)
        if expected_status == 402:
            self.assertIn("mistral_http_402=True", logs)
        self.assertEqual(mistral_invocations, [1, 1])
        self.assertEqual(groq_invocations, [1, 1])
        self.assertEqual(
            result["messages"][-1].content,
            "Groq completed the search.",
        )
        self.assertNotIn("mock_mistral_secret", logs)
        self.assertNotIn("mock_groq_secret", logs)

    def test_search_agent_falls_back_on_mistral_401_for_tool_calls(self):
        error = RuntimeError("mock_mistral_secret authentication failed")
        error.status_code = 401

        self._assert_search_agent_falls_back_for_tool_calls(error, 401)

    def test_search_agent_falls_back_on_mistral_http_402_for_tool_calls(self):
        request = httpx.Request(
            "POST",
            "https://api.mistral.ai/v1/chat/completions",
        )
        response = httpx.Response(402, request=request)
        error = httpx.HTTPStatusError(
            "billing_no_api_budget_configured",
            request=request,
            response=response,
        )

        self._assert_search_agent_falls_back_for_tool_calls(error, 402)

    def test_search_agent_logs_groq_error_after_mistral_402(self):
        mistral = MockMistralChatModel(
            status_code=402,
            error_message="mock_mistral_secret billing failure",
        )
        groq = MockGroqChatModel(
            status_code=429,
            error_message="mock_groq_secret rate limit",
        )
        groq_module = types.ModuleType("langchain_groq")
        groq_module.ChatGroq = lambda **_: groq

        with patch.dict(
            os.environ,
            {
                "MISTRAL_API_KEY": "mock_mistral_secret",
                "GROQ_API_KEY": "mock_groq_secret",
            },
        ), patch.object(
            agents, "ChatMistralAI", return_value=mistral
        ), patch.dict(sys.modules, {"langchain_groq": groq_module}):
            fallback_model = agents._create_chat_model()
            with patch.object(agents, "_chat_model", fallback_model):
                search_agent = agents.build_search_agent()
                with self.assertLogs("agents", level="INFO") as captured:
                    with self.assertRaises(RuntimeError) as raised:
                        search_agent.invoke(
                            {"messages": [("user", "mock topic")]},
                            config=agents.provider_logging_config("search_agent"),
                        )

        logs = "\n".join(captured.output)
        self.assertIn("provider=Mistral mistral_http_402=True", logs)
        self.assertIn("provider=Groq groq_fallback_attempted=True", logs)
        self.assertIn("provider_http_status_code=429", logs)
        self.assertIn(
            "groq_fallback_failed stage=search_agent "
            "fallback_provider=Groq http_status_code=429",
            logs,
        )
        self.assertIn("[REDACTED] rate limit", logs)
        self.assertNotIn("mock_mistral_secret", logs)
        self.assertNotIn("mock_groq_secret", logs)
        self.assertEqual(raised.exception.status_code, 402)

    def test_final_writer_context_is_compact_and_preserves_findings_and_corrections(self):
        key_fact = (
            "The renewable energy project reduced grid emissions by 37 percent."
        )
        search_results = [
            {
                "title": f"Verified source {index}",
                "url": f"https://example.com/source-{index}",
                "content": f"Unrelated search filler {index}. " * 300,
            }
            for index in range(5)
        ]
        scraped_content = (
            "General background with no actionable detail. " * 30
            + f"{key_fact} The reported reduction was measured over three years."
        )
        feedback = (
            "Score: 7/10\n"
            "Factual Consistency:\n- Keep the measured reduction accurate.\n"
            "Prioritized Revision Instructions:\n"
            f"- Preserve and clearly explain this correction: {key_fact}\n"
            + "- Repeated low-priority feedback. " * 300
        )
        report = (
            "# Draft\n## Key Findings\n"
            f"{key_fact}\n## Sources\n1. A source list that is appended later.\n"
        )

        revision_input = pipeline._build_final_revision_input(
            "renewable energy deployment",
            search_results,
            scraped_content,
            report,
            feedback,
        )

        self.assertIn(key_fact, revision_input["report"])
        self.assertNotIn("## Sources", revision_input["report"])
        self.assertIn(key_fact, revision_input["research_evidence"])
        self.assertIn(key_fact, revision_input["feedback"])
        self.assertNotIn("Unrelated search filler", revision_input["research_evidence"])
        self.assertNotIn(scraped_content, revision_input["research_evidence"])
        self.assertLessEqual(len(revision_input["feedback"]), 2400)
        self.assertLess(len(revision_input["research_evidence"]), 5000)

    def test_pipeline_completes_each_stage_with_tool_results(self):
        search_message = ToolMessage(
            content=json.dumps([{
                "title": "Verified source",
                "url": "https://example.com/research",
                "content": "Search result content",
            }]),
            tool_call_id="search-1",
            name="web_search",
        )
        reader_message = ToolMessage(
            content="Scraped research content",
            tool_call_id="scrape-1",
            name="scrape_url",
        )

        class FakeAgent:
            def __init__(self, message):
                self.message = message
                self.config = None

            def invoke(self, _, config=None):
                self.config = config
                return {"messages": [self.message]}

        class FakeChain:
            def __init__(self, text):
                self.text = text
                self.config = None
                self.inputs = None

            def invoke(self, inputs, config=None):
                self.config = config
                self.inputs = inputs
                return self.text

        search_agent = FakeAgent(search_message)
        research_agent = FakeAgent(reader_message)
        writer = FakeChain("# Draft")
        critic = FakeChain("Score: 8/10")
        revision = FakeChain("# Final report")
        with (
            patch.object(pipeline, "build_search_agent", return_value=search_agent),
            patch.object(pipeline, "build_reader_agent", return_value=research_agent),
            patch.object(pipeline, "writer_chain", writer),
            patch.object(pipeline, "critic_chain", critic),
            patch.object(pipeline, "revision_chain", revision),
            patch.object(pipeline, "chunk_text", return_value=["report chunk"]),
            patch.object(pipeline, "create_embeddings", return_value=[[0.0] * 384]),
            patch.object(pipeline, "store_embeddings", return_value=1),
            patch.object(pipeline, "close_client") as close_client,
        ):
            result = pipeline.run_research_pipeline("research topic", "research-id")

        self.assertEqual(result["statuses"]["search"], "DONE")
        self.assertEqual(result["statuses"]["reader"], "DONE")
        self.assertEqual(result["statuses"]["critic"], "DONE")
        self.assertEqual(result["statuses"]["writer"], "DONE")
        self.assertEqual(result["scraped_content"], "Scraped research content")
        self.assertIn("https://example.com/research", result["report"])
        self.assertEqual(search_agent.config["tags"], ["researchmind:search_agent"])
        self.assertEqual(research_agent.config["tags"], ["researchmind:research_agent"])
        self.assertEqual(writer.config["tags"], ["researchmind:report_writer"])
        self.assertEqual(critic.config["tags"], ["researchmind:critic_agent"])
        self.assertEqual(revision.config["tags"], ["researchmind:final_report_writer"])
        self.assertIn("Scraped research content", revision.inputs["research_evidence"])
        self.assertNotIn("scraped_content", revision.inputs)
        close_client.assert_called_once()

    def test_pipeline_converts_billing_errors_and_still_closes_qdrant(self):
        error = RuntimeError("billing_no_api_budget_configured")
        error.code = "billing_no_api_budget_configured"

        class FailingAgent:
            def invoke(self, _, **_kwargs):
                self.config = _kwargs.get("config")
                raise error

        with (
            patch.object(pipeline, "build_search_agent", return_value=FailingAgent()),
            patch.object(pipeline, "close_client") as close_client,
            self.assertRaisesRegex(RuntimeError, "Activate a Mistral subscription"),
        ):
            pipeline.run_research_pipeline("research topic", "research-id")

        close_client.assert_called_once()


if __name__ == "__main__":
    unittest.main()
