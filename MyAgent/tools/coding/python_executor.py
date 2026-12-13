from __future__ import annotations

import multiprocessing as mp
import os
import queue
import textwrap
import traceback
from typing import Any, Dict, List, Tuple


ExecuteResult = Tuple[bool, str, Tuple[bool, ...]]


def _run_python_code(code: str, result_queue: mp.Queue) -> None:
    namespace: Dict[str, Any] = {}
    try:
        exec(code, namespace)
    except BaseException as exc:
        result_queue.put(
            {
                "passed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
    else:
        result_queue.put({"passed": True, "error_type": "", "error": "", "traceback": ""})


def _run_with_timeout(code: str, timeout: float) -> Dict[str, Any]:
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    result_queue: mp.Queue = ctx.Queue()
    process = ctx.Process(target=_run_python_code, args=(code, result_queue))
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join()
        return {
            "passed": False,
            "error_type": "TimeoutError",
            "error": f"Timed out after {timeout:g}s",
            "traceback": "",
        }

    if not result_queue.empty():
        return result_queue.get()
    return {
        "passed": False,
        "error_type": "RuntimeError",
        "error": f"Test worker exited without reporting a verdict (exit code {process.exitcode})",
        "traceback": "",
    }


def strip_python_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text

    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def execute_code_get_return(code: str, timeout: int = 5) -> Any:
    def _runner(result_queue: mp.Queue) -> None:
        local_vars = {}
        try:
            exec(textwrap.dedent(code), {}, local_vars)
            result = local_vars.get("answer")
            if callable(result):
                result = result()
            result_queue.put(result)
        except Exception:
            result_queue.put(f"Error occurred:\n{traceback.format_exc()}")

    result_queue: mp.Queue = mp.Queue()
    process = mp.Process(target=_runner, args=(result_queue,))
    process.start()

    try:
        result = result_queue.get(timeout=timeout)
    except queue.Empty:
        process.terminate()
        process.join()
        return f"Timeout (> {timeout}s)"
    else:
        process.join()
        return result


class PyExecutor:
    def execute(self, func: str, tests: List[str], timeout: int = 5, verbose: bool = True) -> ExecuteResult:
        del verbose
        imports = "from typing import *\n"
        code = strip_python_fence(func)
        success_tests: List[str] = []
        failed_tests: List[str] = []
        states: List[bool] = []

        for test in tests:
            test_code = f"{imports}{code}\n{test}\n"
            result = _run_with_timeout(test_code, timeout)
            passed = bool(result.get("passed"))
            states.append(passed)
            if passed:
                success_tests.append(test)
            else:
                error = result.get("error", "")
                error_type = result.get("error_type", "")
                failed_tests.append(f"{test} # {error_type}: {error}".rstrip())

        is_passing = all(states) if tests else True
        feedback = "Tests passed:\n" + "\n".join(success_tests) + "\n\nTests failed:"
        feedback += "\n" + "\n".join(failed_tests)
        return is_passing, feedback, tuple(states)

    def evaluate_humaneval(self, full_code: str, test: str, timeout: int = 5) -> Dict[str, Any]:
        code = f"from typing import *\n{full_code}\n{test}\n"
        result = _run_with_timeout(code, timeout)
        return {
            "passed": bool(result.get("passed")),
            "error_type": str(result.get("error_type", "")),
            "error": str(result.get("error", "")),
        }
