"""Shared dataclasses passed between modules (Frame, Landmarks, Measurement, FramingResult, Command, StateInfo).

Role in the pipeline: the common vocabulary every module speaks, so modules stay independent.

Filled in during Phase 1 (Frame) and later phases as each type is first needed.
"""
