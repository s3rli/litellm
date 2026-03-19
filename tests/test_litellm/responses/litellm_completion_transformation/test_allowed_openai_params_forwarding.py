import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(
    0, os.path.abspath("../../..")
)  # Adds the parent directory to the system path

import litellm
from litellm.types.utils import ModelResponse, Usage, Choices, Message


class TestAllowedOpenaiParamsForwarding:
    """Verify allowed_openai_params reaches litellm.acompletion through the Responses API completion transformation path."""

    @pytest.mark.asyncio
    async def test_allowed_openai_params_forwarded_to_acompletion(self):
        """When responses_api_provider_config is None and allowed_openai_params is set,
        acompletion receives allowed_openai_params in its kwargs."""

        mock_completion_response = ModelResponse(
            id="chatcmpl-test123",
            choices=[
                Choices(
                    index=0,
                    message=Message(role="assistant", content="Hello"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model="bedrock/kimi-k2-thinking",
        )

        allowed_params = ["tools", "parallel_tool_calls"]

        with patch(
            "litellm.get_llm_provider",
            return_value=("kimi-k2-thinking", "bedrock", None, None),
        ), patch(
            "litellm.responses.main.ProviderConfigManager.get_provider_responses_api_config",
            return_value=None,
        ), patch(
            "litellm.acompletion",
            new_callable=AsyncMock,
            return_value=mock_completion_response,
        ) as mock_acompletion:
            await litellm.aresponses(
                model="bedrock/kimi-k2-thinking",
                input="Hello",
                allowed_openai_params=allowed_params,
            )

            mock_acompletion.assert_called_once()
            call_kwargs = mock_acompletion.call_args
            assert call_kwargs.kwargs.get("allowed_openai_params") == allowed_params or \
                call_kwargs[1].get("allowed_openai_params") == allowed_params, \
                f"allowed_openai_params not found in acompletion call. Got kwargs: {call_kwargs}"

    @pytest.mark.asyncio
    async def test_allowed_openai_params_none_by_default(self):
        """When allowed_openai_params is not provided, it should not appear or be None in acompletion kwargs."""

        mock_completion_response = ModelResponse(
            id="chatcmpl-test456",
            choices=[
                Choices(
                    index=0,
                    message=Message(role="assistant", content="Hi"),
                    finish_reason="stop",
                )
            ],
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            model="bedrock/kimi-k2-thinking",
        )

        with patch(
            "litellm.get_llm_provider",
            return_value=("kimi-k2-thinking", "bedrock", None, None),
        ), patch(
            "litellm.responses.main.ProviderConfigManager.get_provider_responses_api_config",
            return_value=None,
        ), patch(
            "litellm.acompletion",
            new_callable=AsyncMock,
            return_value=mock_completion_response,
        ) as mock_acompletion:
            await litellm.aresponses(
                model="bedrock/kimi-k2-thinking",
                input="Hello",
            )

            mock_acompletion.assert_called_once()
            call_kwargs = mock_acompletion.call_args
            all_kwargs = {**dict(zip(mock_acompletion.call_args[0], [])), **call_kwargs[1]} if call_kwargs[1] else {}
            assert all_kwargs.get("allowed_openai_params") is None, \
                "allowed_openai_params should be None when not explicitly provided"
