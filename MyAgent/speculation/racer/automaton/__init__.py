try:
    from .Automaton import Automaton as Automaton
except ModuleNotFoundError as error:
    if error.name != __name__ + ".Automaton":
        raise
    raise ImportError(
        "Build the RACER extension with the benchmark Python interpreter. See the RACER instructions in README.md."
    ) from error
