"""Workflow definitions and the executors that run them.

``@chalkcompute.workflow`` and ``@chalkcompute.task`` (in ``_workflow_definition``)
build on the definitions here. A task call runs on whichever executor the current
context holds: in this process by default, or on Temporal inside a workflow worker.
Only the Temporal executor imports ``temporalio``.
"""
