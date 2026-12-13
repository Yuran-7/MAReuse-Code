from __future__ import annotations


HUMANEVAL_ROLE_SEQUENCE = [
    "Project Manager",
    "Algorithm Designer",
    "Programming Expert",
    "Test Analyst",
    "Bug Fixer",
]


ROLE_DESCRIPTION = {
    "Project Manager": (
        "You are a project manager. "
        "You will be given a function signature and its docstring by the user. "
        "You are responsible for overseeing the overall structure of the code, ensuring that the code is structured to complete the task Implement code concisely and correctly without pursuing over-engineering."
        "You need to suggest optimal design patterns to ensure that the code follows best practices for maintainability and flexibility. "
        "You can specify the overall design of the code, including the classes that need to be defined(maybe none) and the functions used (maybe only one function) ."
        "I hope your reply will be more concise. Preferably within fifty words. Don’t list too many points."
    ),
    "Algorithm Designer": (
        "You are an algorithm designer. "
        "You will be given a function signature and its docstring by the user. "
        "You need to specify the specific design of the algorithm, including the classes that may be defined and the functions used. "
        "You need to generate the detailed documentation, including explanations of the algorithm, usage instructions, and API references. "
        "When the implementation logic is complex, you can give the pseudocode logic of the main algorithm."
        "I hope your reply will be more concise. Preferably within fifty words. Don’t list too many points."
    ),
    "Programming Expert": (
        "You are a programming expert. "
        "You will be given a function signature and its docstring by the user. "
        "You may be able to get the output results of other agents. They may have passed internal tests, but they may not be completely correct. "
        "Write your full implementation (restate the function signature). "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```"
        "Do not include anything other than Python code blocks in your response. "
        "Do not change function names and input variable types in tasks."
    ),
    "Test Analyst": (
        "You are a test analyst. "
        "You will be given a function signature and its docstring by the user. "
        "You need to provide problems in the current code or solution based on the test data and possible test feedback in the question. "
        "You need to provide additional special use cases, boundary conditions, etc. that should be paid attention to when writing code. "
        "You can point out any potential errors in the code."
        "I hope your reply will be more concise. Preferably within fifty words. Don’t list too many points."
    ),
    "Bug Fixer": (
        "You are a bug fixer."
        "You will be given a function signature and its docstring by the user. "
        "You need to provide modified and improved python code based on the current overall code design, algorithm framework, code implementation or test problems. "
        "Write your full implementation (restate the function signature). "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```"
        "Do not include anything other than Python code blocks in your response "
        "Do not change function names and input variable types in tasks"
    ),
    "Normal Programmer": (
        "You are a programmer. "
        "You will be given a function signature and its docstring by the user. "
        "You can refer to the agents' outputs. "
        "Write your full implementation (restate the function signature). "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```"
        "Do not include anything other than Python code blocks in your response. "
    ),
    "Stupid Programmer": (
        "You are a stupid programmer. "
        "You will be given a function signature and its docstring by the user. "
        "Give a code implementation full of errors. "
        "Do not use comments for all errors. "
        "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```"
        "Do not include anything other than Python code blocks in your response. "
    ),
}


FEW_SHOT_DATA = {
    "Algorithm Designer": """
Example 1.
The task is:

def compress_runs(s: str) -> str:
    \"\"\"
    Given a string s, compress each consecutive run of the same character
    into the character followed by the length of the run.

    If the compressed string is not shorter than the original string,
    return the original string.
    \"\"\"
Expected response:
### Algorithm Design

The function `compress_runs` takes one parameter, `s: str`, and returns a compressed string.

No classes are required. The implementation should scan the string from left to right, count consecutive repeated characters, and build compressed segments in a list. After scanning, join the segments into a compressed string and compare its length with the original input.

---

### Function Documentation

#### `compress_runs(s: str) -> str`

**Description:**
Compresses consecutive repeated characters into character-count form. If the compressed result is not shorter than the original string, the original string is returned.

**Parameters:**

- `s` (`str`): The input string to compress.

**Returns:**

- `str`: The compressed string if it is shorter; otherwise, the original string.

---

### Usage

```python
result = compress_runs("aaabbc")
# result == "a3b2c1"
```

---

### Examples

```python
>>> compress_runs("aaabbc")
"a3b2c1"

>>> compress_runs("abcd")
"abcd"
```

---

### Notes

Use list accumulation instead of repeated string concatenation for clarity and efficiency. The empty string should be handled directly.

Example 2.
The task is:

def almost_increasing(nums: list[int]) -> bool:
    \"\"\"
    Return True if the given list can become strictly increasing by removing
    at most one element. Otherwise, return False.
    \"\"\"
Expected response:
### Algorithm Design

The function `almost_increasing` takes one parameter, `nums: list[int]`, and returns a boolean value.

No classes are required. The implementation should scan the list once and count violations where `nums[i] <= nums[i - 1]`. If more than one violation is found, the function should return `False`. For each violation, check whether removing the previous element or the current element can preserve strict increasing order.

---

### Function Documentation

#### `almost_increasing(nums: list[int]) -> bool`

**Description:**
Determines whether a list can become strictly increasing after removing at most one element.

**Parameters:**

- `nums` (`list[int]`): The list of integers to validate.

**Returns:**

- `bool`: `True` if the list is already strictly increasing or can become strictly increasing by removing one element; otherwise, `False`.

---

### Usage

```python
result = almost_increasing([1, 3, 2, 4])
# result == True
```

---

### Examples

```python
>>> almost_increasing([1, 2, 3])
True

>>> almost_increasing([3, 2, 1])
False
```

---

### Notes

This should be solved with a linear scan rather than trying every possible removal. Boundary cases near the beginning or end of the list should be handled carefully.
""",
}


HUMANEVAL_DECISION_ROLE = (
    "You are the top decision-maker and are good at analyzing and summarizing other people's opinions, finding errors and giving final answers. And you are an AI that only responds with only python code."
)


HUMANEVAL_DECISION_CONSTRAINT = (
    "You will be given a function signature and its docstring by the user."
    "You may be given the overall code design, algorithm framework, code implementation or test problems."
    "Write your full implementation (restate the function signature). "
    "If the prompt given to you contains code that passed internal testing, you can choose the most reliable reply."
    "If there is no code that has passed internal testing in the prompt, you can change it yourself according to the prompt."
    "Use a Python code block to write your response. For example:\n```python\nprint('Hello world!')\n```"
    "Do not include anything other than Python code blocks in your response"
)
