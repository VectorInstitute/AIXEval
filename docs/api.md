# API Reference

Start with [Use as a library](getting-started/library.md). The public API
is what `aixeval` exports plus the `__all__` of the modules below.

## Package

::: aixeval
    options:
      show_root_heading: true
      show_root_full_path: true

## Evaluate

::: aixeval.evaluation
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - evaluate
        - Scorecard

## Ingest

::: aixeval.ingest
    options:
      show_root_heading: true
      show_root_full_path: true

## Scorecard

::: aixeval.scorecard
    options:
      show_root_heading: true
      show_root_full_path: true

## Judge configuration

::: aixeval.judge.config
    options:
      show_root_heading: true
      show_root_full_path: true
      members:
        - build_client
        - build_client_from_env
        - available_providers
        - default_model_for

::: aixeval.judge.openai_compatible_client
    options:
      show_root_heading: true
      show_root_full_path: true

## Bundles and rebanding

::: aixeval.bundle
    options:
      show_root_heading: true
      show_root_full_path: true

::: aixeval.reband
    options:
      show_root_heading: true
      show_root_full_path: true
