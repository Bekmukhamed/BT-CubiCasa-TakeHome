
import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--jsonl",
        action="store",
        default=None,
        help="Path to a JSONL to validate"
    )
    parser.addoption(
        "--max-errors",
        type=int,
        default=20,
        help="Stop after this many failing lines (default: 20; use 0 for unlimited)"
    )


@pytest.fixture(scope="session")
def jsonl_path(request):
    return request.config.getoption("--jsonl")


@pytest.fixture(scope="session")
def max_errors(request):
    return request.config.getoption("--max-errors")
