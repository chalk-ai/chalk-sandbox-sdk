"""Workflows for test_workflow_run_handle.py, deployed as a workflow worker."""

import asyncio

from chalk.workflows import workflow


@workflow
async def run_handle_echo(value: str) -> dict:
    return {"echo": value}


@workflow
async def run_handle_sleep(seconds: float) -> str:
    await asyncio.sleep(seconds)
    return "slept"
