"""SGLang imports this package in the multimodal tokenizer process.

On 0.5.10.post1 a single request acquires its LoRA before tokenization.
If tokenization fails or is cancelled, the request never reaches the scheduler.
The normal result handler will never release this request's LoRA.
"""

import asyncio
from functools import wraps
import logging
import os

_AFFECTED = "0.5.10.post1"
_logger = logging.getLogger(__name__)


def install(manager, release):
    if release != _AFFECTED:
        return
    tokenize = manager._tokenize_one_request
    if getattr(tokenize, "_roboareal_lora_cleanup", False):
        return

    @wraps(tokenize)
    async def checked(self, obj):
        try:
            return await tokenize(self, obj)
        except (Exception, asyncio.CancelledError):
            # Only the normalized top-level single request owns this reference.
            # Batched subrequests can share IDs and have a separate lifecycle.
            if (
                getattr(obj, "is_single", False) is True
                and isinstance(obj.lora_path, str)
                and obj.lora_path
                and isinstance(obj.lora_id, str)
                and (state := self.rid_to_state.get(obj.rid)) is not None
                and state.obj is obj
            ):
                del self.rid_to_state[obj.rid]
                await self.lora_registry.release(obj.lora_id)
            raise

    checked._roboareal_lora_cleanup = True
    manager._tokenize_one_request = checked
    _logger.info("Enabled pre-dispatch LoRA cleanup for SGLang %s", release)


if os.environ.get("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE") == __name__:
    from sglang.version import __version__

    if __version__ == _AFFECTED:
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        install(TokenizerManager, __version__)
    else:
        _logger.info("Using native LoRA request cleanup on SGLang %s", __version__)
