from __future__ import annotations
import ast
import operator as op
import re
import math
import sympy as sp
from typing import Any, Dict, Union
from tool_base import Tool, ToolContext, assert_required


class CalculatorTool:
    name = "calculator"

    # Supported mathematical operators
    _operators = {
        ast.Add: op.add,
        ast.Sub: op.sub,
        ast.Mult: op.mul,
        ast.Div: op.truediv,
        ast.Pow: op.pow,
        ast.USub: op.neg,
        ast.Mod: op.mod,
    }

    # Supported math functions
    _supported_functions = {
        'sin': math.sin,
        'cos': math.cos,
        'tan': math.tan,
        'exp': math.exp,
        'log': math.log,
        'log10': math.log10,
        'sqrt': math.sqrt,
        'asin': math.asin,
        'acos': math.acos,
        'atan': math.atan,
        'sinh': math.sinh,
        'cosh': math.cosh,
        'tanh': math.tanh
    }

    def validate(self, data: Any) -> Dict[str, Any]:
        if isinstance(data, dict):
            assert_required(data, ["expression"])
            if not isinstance(data["expression"], str):
                raise TypeError("expression must be a string")
            return {"expression": data["expression"].strip()}
        elif isinstance(data, str):
            return {"expression": data.strip()}
        else:
            raise TypeError("data must be a dictionary or a string")

    def execute(self, input_data: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
        expr = input_data["expression"]

        # Handle calculus (derivative/integral)
        calculus_result = self.handle_calculus_operations(expr)
        if calculus_result:
            return calculus_result

        # Otherwise, evaluate arithmetic expression
        math_expr = self._extract_math_expression(expr)
        result = self._safe_eval(math_expr)
        return {"result": result}


    def handle_calculus_operations(self, text: str) -> Union[Dict[str, Any], None]:
        text_lower = text.strip().lower()
        print(f"DEBUG: Processing calculus query: '{text_lower}'")

        # Patterns for differentiation and integration
        diff_patterns = [
            r'(?:derivation|derivative|differentiate|derivate)(?:\s+of)?\s*(.+?)(?:\s+with\s+respect\s+to\s+(\w+))?\s*$',
            r'd/d(\w+)\s*(.+?)\s*$',
            r'find\s+the\s+derivative\s+of\s+(.+?)(?:\s+with\s+respect\s+to\s+(\w+))?\s*$',
            r'(.+?)\s+(?:derivation|derivative|differentiate)(?:\s+with\s+respect\s+to\s+(\w+))?$'
        ]

        int_patterns = [
            r'(?:integrate|integration|integral)(?:\s+of)?\s*(.+?)(?:\s+with\s+respect\s+to\s+(\w+))?\s*$',
            r'int\s+(.+?)\s*d(\w+)\s*$',
            r'find\s+the\s+integral\s+of\s+(.+?)(?:\s+with\s+respect\s+to\s+(\w+))?$',
            r'(.+?)\s+(?:integrate|integral)(?:\s+with\s+respect\s+to\s+(\w+))?$'
        ]
        

        # --- DIFFERENTIATION ---
        for i, pattern in enumerate(diff_patterns):
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                print(f"DEBUG: Pattern {i} matched for differentiation: {match.groups()}")
                if 'd/d' in pattern:
                    variable = match.group(1)
                    expression = match.group(2)
                else:
                    expression = match.group(1)
                    variable = match.group(2) or 'x'

                if expression and expression.strip():
                    derivative = self._differentiate(expression.strip(), variable.strip())
                    return {
                        'result': derivative,
                        'type': 'derivative',
                        'variable': variable
                    }

        # --- INTEGRATION ---
        for i, pattern in enumerate(int_patterns):
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                print(f"DEBUG: Pattern {i} matched for integration: {match.groups()}")
                expression = match.group(1)
                variable = match.group(2) or 'x'
                if expression and expression.strip():
                    integral = self._integrate(expression.strip(), variable.strip())
                    return {
                        'result': integral,
                        'type': 'integral',
                        'variable': variable
                    }

        return None

    def _differentiate(self, expression: str, variable: str = 'x') -> str:
        """Differentiate a symbolic expression using SymPy."""
        expression = expression.replace('^', '**').replace("\\", "").strip()
        try:
            var = sp.Symbol(variable)
            expr = sp.sympify(expression)
            derivative = sp.diff(expr, var)
            return str(sp.expand(sp.simplify(derivative)))
        except Exception as e:
            raise ValueError(f"Cannot differentiate: {expression}. Error: {e}")

    def _integrate(self, expression: str, variable: str = 'x') -> str:
        """Integrate a symbolic expression using SymPy."""
        expression = expression.replace('^', '**').replace("\\", "").strip()
        try:
            var = sp.Symbol(variable)
            expr = sp.sympify(expression)
            integral = sp.integrate(expr, var)
            return str(sp.simplify(integral)) + " + C"
        except Exception as e:
            raise ValueError(f"Cannot integrate: {expression}. Error: {e}")

    def _extract_math_expression(self, text: str) -> str:
        text_lower = text.strip().lower()

        calculus_keywords = ['derivation', 'derivative', 'differentiate', 'integrate', 'integral', 'd/d']
        if any(keyword in text_lower for keyword in calculus_keywords):
            return text

        patterns = [
            r'(?:calculate|compute|what is|what\'s|evaluate)\s+(.+?)(?:\?|$)',
            r'^\s*([0-9+\-*/().\sx]+)\s*$',
        ]

        for pattern in patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                math_expr = match.group(1).strip()
                return re.sub(r'\s+', '', math_expr)

        return re.sub(r'\s+', '', text.strip())

    def _safe_eval(self, expr: str) -> float:
        if not expr:
            raise ValueError("Empty expression")

        if any(char.isalpha() for char in expr):
            raise ValueError(f"Cannot evaluate expression with variables: {expr}")

        if '/0' in expr or re.search(r'/\s*0(?!\.)', expr):
            raise ValueError("Division by zero")

        if re.search(r'[^0-9+\-*/().\s]', expr):
            raise ValueError(f"Invalid characters in expression: {expr}")

        try:
            node = ast.parse(expr, mode="eval").body
            return float(self._eval(node))
        except SyntaxError:
            raise ValueError(f"Invalid mathematical expression: {expr}")
        except ZeroDivisionError:
            raise ValueError("Division by zero")
        except OverflowError:
            raise ValueError("Result too large")
        except Exception as e:
            raise ValueError(f"Evaluation error: {str(e)}")

    def _eval(self, node: ast.AST) -> float:
        if isinstance(node, ast.Num):
            return node.n
        if isinstance(node, ast.BinOp) and type(node.op) in self._operators:
            left = self._eval(node.left)
            right = self._eval(node.right)
            if type(node.op) == ast.Div and right == 0:
                raise ZeroDivisionError("Division by zero")
            return self._operators[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._operators:
            operand = self._eval(node.operand)
            return self._operators[type(node.op)](operand)
        if isinstance(node, ast.Call):
            func_name = node.func.id if isinstance(node.func, ast.Name) else None
            if func_name in self._supported_functions:
                if len(node.args) != 1:
                    raise ValueError(f'Function {func_name} requires exactly one argument')
                arg_value = self._eval(node.args[0])
                if func_name == 'log' and arg_value <= 0:
                    raise ValueError('Logarithm of non-positive number')
                if func_name == 'sqrt' and arg_value < 0:
                    raise ValueError('Square root of negative number')
                if func_name in ['asin', 'acos'] and not (-1 <= arg_value <= 1):
                    raise ValueError(f'Outside of domain for {func_name}')
                return self._supported_functions[func_name](arg_value)
            else:
                raise ValueError(f'Unsupported function: {func_name}')
        raise ValueError(f"Unsupported expression type: {type(node).__name__}")


    def run_calculator(self):
        ctx = ToolContext() if 'ToolContext' in globals() else None

        print("Enhanced Calculator with Calculus Support")
        print("  Type 'exit' to quit")
        print("-" * 50)

        while True:
            user_input = input("\nEnter expression: ").strip()
            if user_input.lower() in ('exit', 'quit'):
                print("Exiting calculator")
                break

            if not user_input:
                continue

            try:
                valid = self.validate({"expression": user_input})
                result = self.execute(valid, ctx)
                if 'error' in result:
                    print(f"Error: {result['error']}")
                else:
                    if result.get('type') == 'derivative':
                        print(f"Derivative with respect to {result['variable']}: {result['result']}")
                    elif result.get('type') == 'integral':
                        print(f"Integral with respect to {result['variable']}: {result['result']}")
                    else:
                        print(f"Result: {result['result']}")
            except Exception as e:
                print(f"Error: {str(e)}")



if __name__ == "__main__":
    calc = CalculatorTool()
    calc.run_calculator()
