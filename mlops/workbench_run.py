"""Optional local integration check that executes both component drivers."""

from mlops.experiments import experiment_driver
from mlops.model_registry import model_registry_driver


def main() -> int:
    """Invoke component drivers in sequence for a Workbench integration check.

    Each component remains independently executable through its own driver. This
    helper contains no component orchestration logic and is not required in a
    production scheduler.
    """

    if experiment_driver.main([]) != 0:
        return 1
    return model_registry_driver.main()


if __name__ == "__main__":
    raise SystemExit(main())
