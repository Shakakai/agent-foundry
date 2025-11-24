"""
Mock tools for the code reviewer agent.

These tools simulate common code analysis operations that an agent might use
to review code quality, detect issues, and suggest improvements.
"""
import re
from typing import Any,Dict,List,Optional, Dict, List, Optional, Any


def check_complexity(code: str) -> Dict[str, Any]:
    """
    Estimate code complexity based on simple heuristics.

    Args:
        code: The source code to analyze

    Returns:
        Dictionary with complexity metrics
    """
    lines = code.strip().split('\n')
    non_empty_lines = [line for line in lines if line.strip() and not line.strip().startswith('#')]

    # Count decision points (if, elif, for, while, and, or)
    decision_points = 0
    decision_points += len(re.findall(r'\bif\b', code))
    decision_points += len(re.findall(r'\belif\b', code))
    decision_points += len(re.findall(r'\bfor\b', code))
    decision_points += len(re.findall(r'\bwhile\b', code))
    decision_points += len(re.findall(r'\band\b', code))
    decision_points += len(re.findall(r'\bor\b', code))

    # Estimate cyclomatic complexity (simplified)
    cyclomatic_complexity = decision_points + 1

    # Determine complexity level
    if cyclomatic_complexity <= 5:
        level = "low"
    elif cyclomatic_complexity <= 10:
        level = "moderate"
    else:
        level = "high"

    return {
        "cyclomatic_complexity": cyclomatic_complexity,
        "decision_points": decision_points,
        "lines_of_code": len(non_empty_lines),
        "complexity_level": level
    }


def detect_common_issues(code: str) -> Dict[str, Any]:
    """
    Detect common code issues and anti-patterns.

    Args:
        code: The source code to analyze

    Returns:
        Dictionary with detected issues
    """
    issues = []

    # Check for bare except
    if re.search(r'except\s*:', code):
        issues.append({
            "type": "bare_except",
            "severity": "major",
            "description": "Bare except clause catches all exceptions, including system exits"
        })

    # Check for mutable default arguments
    if re.search(r'def\s+\w+\([^)]*=\s*\[', code) or re.search(r'def\s+\w+\([^)]*=\s*\{', code):
        issues.append({
            "type": "mutable_default_argument",
            "severity": "major",
            "description": "Mutable default arguments can lead to unexpected behavior"
        })

    # Check for shadowing built-ins
    builtins = ['list', 'dict', 'set', 'str', 'int', 'float', 'sum', 'max', 'min', 'id', 'type']
    for builtin in builtins:
        if re.search(rf'\b{builtin}\s*=', code):
            issues.append({
                "type": "shadowing_builtin",
                "severity": "minor",
                "description": f"Variable '{builtin}' shadows Python built-in"
            })

    # Check for very long lines (>100 chars)
    long_lines = [i+1 for i, line in enumerate(code.split('\n')) if len(line) > 100]
    if long_lines:
        issues.append({
            "type": "long_lines",
            "severity": "minor",
            "description": f"Lines exceed 100 characters: {long_lines[:3]}"
        })

    # Check for missing docstrings on functions
    func_matches = re.finditer(r'def\s+\w+\([^)]*\):', code)
    for match in func_matches:
        # Look for docstring after function definition
        func_end = match.end()
        next_lines = code[func_end:func_end+200]
        if not re.search(r'^\s*"""', next_lines, re.MULTILINE):
            issues.append({
                "type": "missing_docstring",
                "severity": "minor",
                "description": "Function missing docstring"
            })
            break  # Only report once

    return {
        "issue_count": len(issues),
        "issues": issues,
        "has_critical": any(i["severity"] == "critical" for i in issues),
        "has_major": any(i["severity"] == "major" for i in issues)
    }


def check_naming_conventions(code: str, language: str = "python") -> Dict[str, Any]:
    """
    Check if code follows naming conventions.

    Args:
        code: The source code to analyze
        language: Programming language (currently supports 'python')

    Returns:
        Dictionary with naming convention violations
    """
    violations = []

    if language.lower() == "python":
        # Check for camelCase function names (should be snake_case)
        camel_funcs = re.findall(r'def\s+([a-z]+[A-Z]\w+)\(', code)
        if camel_funcs:
            violations.append({
                "type": "function_naming",
                "description": f"Functions should use snake_case: {camel_funcs[:3]}",
                "count": len(camel_funcs)
            })

        # Check for snake_case class names (should be PascalCase)
        snake_classes = re.findall(r'class\s+([a-z_]+[a-z])\(', code)
        if snake_classes:
            violations.append({
                "type": "class_naming",
                "description": f"Classes should use PascalCase: {snake_classes[:3]}",
                "count": len(snake_classes)
            })

        # Check for SCREAMING_SNAKE_CASE that aren't constants
        # (This is simplified - real check would need more context)
        all_caps_vars = re.findall(r'\b([A-Z_]{3,})\s*=', code)
        non_constant_caps = [v for v in all_caps_vars if not v.startswith('__')]
        if len(non_constant_caps) > 3:  # Likely not all constants
            violations.append({
                "type": "variable_naming",
                "description": "Too many SCREAMING_SNAKE_CASE variables (should be constants only)",
                "count": len(non_constant_caps)
            })

    return {
        "violations_count": len(violations),
        "violations": violations,
        "follows_conventions": len(violations) == 0
    }


def estimate_test_coverage(code: str) -> Dict[str, Any]:
    """
    Estimate if code has associated tests based on structure.

    Args:
        code: The source code to analyze

    Returns:
        Dictionary with test coverage estimation
    """
    # Count testable functions (public functions)
    public_funcs = len(re.findall(r'def\s+([a-zA-Z]\w*)\(', code))
    private_funcs = len(re.findall(r'def\s+_\w+\(', code))
    testable_funcs = public_funcs - private_funcs

    # Check if this looks like a test file
    is_test_file = 'test_' in code.lower() or 'import pytest' in code or 'import unittest' in code

    # Count test functions
    test_funcs = len(re.findall(r'def\s+test_\w+\(', code))

    if is_test_file:
        coverage_status = "is_test_file"
        estimated_coverage = 100.0 if test_funcs > 0 else 0.0
    elif testable_funcs == 0:
        coverage_status = "no_testable_functions"
        estimated_coverage = 100.0  # Nothing to test
    else:
        coverage_status = "needs_tests"
        estimated_coverage = 0.0

    return {
        "testable_functions": testable_funcs,
        "is_test_file": is_test_file,
        "test_count": test_funcs,
        "coverage_status": coverage_status,
        "estimated_coverage_percent": estimated_coverage
    }


def check_security_issues(code: str) -> Dict[str, Any]:
    """
    Check for common security issues in code.

    Args:
        code: The source code to analyze

    Returns:
        Dictionary with security findings
    """
    security_issues = []

    # Check for SQL injection vulnerabilities
    if re.search(r'execute\s*\([^)]*%s|execute\s*\([^)]*\+', code):
        security_issues.append({
            "type": "sql_injection",
            "severity": "critical",
            "description": "Possible SQL injection vulnerability - use parameterized queries"
        })

    # Check for eval() usage
    if re.search(r'\beval\s*\(', code):
        security_issues.append({
            "type": "dangerous_eval",
            "severity": "critical",
            "description": "eval() is dangerous and can execute arbitrary code"
        })

    # Check for shell=True in subprocess
    if re.search(r'shell\s*=\s*True', code):
        security_issues.append({
            "type": "shell_injection",
            "severity": "major",
            "description": "Using shell=True in subprocess can lead to command injection"
        })

    # Check for hardcoded secrets/passwords
    if re.search(r'password\s*=\s*["\'](?!.*\{|\$)', code, re.IGNORECASE):
        security_issues.append({
            "type": "hardcoded_secret",
            "severity": "critical",
            "description": "Possible hardcoded password/secret - use environment variables"
        })

    # Check for pickle usage (can be unsafe)
    if re.search(r'import pickle|from pickle', code):
        security_issues.append({
            "type": "unsafe_deserialization",
            "severity": "major",
            "description": "pickle can execute arbitrary code during deserialization"
        })

    return {
        "security_issue_count": len(security_issues),
        "security_issues": security_issues,
        "has_critical_security_issues": any(i["severity"] == "critical" for i in security_issues),
        "security_score": max(0, 10 - len(security_issues) * 2)
    }


def suggest_refactoring(code: str) -> Dict[str, Any]:
    """
    Suggest potential refactoring opportunities.

    Args:
        code: The source code to analyze

    Returns:
        Dictionary with refactoring suggestions
    """
    suggestions = []

    # Check for duplicate code patterns (simplified)
    lines = code.split('\n')
    code_blocks = {}
    for i in range(len(lines) - 2):
        block = '\n'.join(lines[i:i+3])
        if block.strip():
            code_blocks[block] = code_blocks.get(block, 0) + 1

    duplicates = [(block, count) for block, count in code_blocks.items() if count > 1]
    if duplicates:
        suggestions.append({
            "type": "duplicate_code",
            "description": f"Found {len(duplicates)} duplicate code blocks - consider extracting to functions"
        })

    # Check for long functions (>50 lines)
    func_pattern = r'def\s+\w+\([^)]*\):'
    func_matches = list(re.finditer(func_pattern, code))
    for i, match in enumerate(func_matches):
        start = match.end()
        end = func_matches[i+1].start() if i+1 < len(func_matches) else len(code)
        func_body = code[start:end]
        func_lines = [l for l in func_body.split('\n') if l.strip()]
        if len(func_lines) > 50:
            suggestions.append({
                "type": "long_function",
                "description": f"Function has {len(func_lines)} lines - consider breaking into smaller functions"
            })

    # Check for deeply nested code
    max_indent = 0
    for line in lines:
        if line.strip():
            indent = len(line) - len(line.lstrip())
            max_indent = max(max_indent, indent // 4)  # Assuming 4-space indents

    if max_indent > 4:
        suggestions.append({
            "type": "deep_nesting",
            "description": f"Code has {max_indent} levels of nesting - consider extracting to functions"
        })

    # Check for too many parameters
    param_pattern = r'def\s+\w+\(([^)]+)\):'
    for match in re.finditer(param_pattern, code):
        params = match.group(1)
        param_count = len([p for p in params.split(',') if p.strip()])
        if param_count > 5:
            suggestions.append({
                "type": "too_many_parameters",
                "description": f"Function has {param_count} parameters - consider using a config object"
            })

    return {
        "suggestion_count": len(suggestions),
        "suggestions": suggestions[:5],  # Limit to top 5
        "refactoring_priority": "high" if len(suggestions) > 3 else "medium" if len(suggestions) > 0 else "low"
    }
