"""Qwen4 model-family package.

Qwen4-35B-A3B keeps Qwen3.8's XML ``<tool_call>`` / ``<think>`` wire, so every
leaf here subclasses the ``qwen3_8`` class of the same surface and re-declares
only the registry key. Request building, history windowing, and response
parsing are inherited unchanged.

Import leaf modules directly, or call :func:`lite.agents.bootstrap.register_all`
for built-in registration.
"""
