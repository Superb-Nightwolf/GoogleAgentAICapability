"""Catalog-driven compatibility layer for the experiment capability.

The single ``generic_adapter`` loads model-owned configuration, prepares
candidates, invokes independent data-science packages, and translates output for
logging. Actual dataset, preprocessing, and training logic does not belong here.
New model integrations are added to ``config.yaml`` without Python changes.
"""
