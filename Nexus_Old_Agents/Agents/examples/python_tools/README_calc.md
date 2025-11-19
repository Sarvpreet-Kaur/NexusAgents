### from __future__ import annotations:
    postpones the evaluation of type annotations, storing them as strings in the __annotations__ dictionary instead of evaluating them immediately at function definition time.

### import ast 
    AST lets us see what kind of code user is submitting 
    we can choose only safe operations(numbers,=,-,+,*,/....)
    function calls, loops other such things are rejected.

### from typing import Any, Dict
    Any - data types of the inputs 
    Dict[str,Any] -> Dict is from typing , accepts Any values of string keys

    {
    "expression": "2 + 3",
    "other_meta": 123
    }

    makes it clear that the data is JSON like dictionary.

### _operators[]
    _operators are the operations we wish to perform on the expression.
    _operators is a dictionary that maps the AST nodes to the corresponding operations.
    _operators is a private variable because it is not needed outside the class.

### vaildate(Any) -> Dict[str,Any]
    validate is a method that validates the input data.
    it can be a dictionary or a string.
    if it is a dictionary, it validates the expression key.
    if it is a string, it returns the expression key.
    if it is not a dictionary or a string, it raises a TypeError.

### execute()
    main entry point for calculator tool.
    Makes the calculator tool , LLM friendly, 
    Returns a predictable dictionary that can be read by other agents or UI.

### _extract_math_expression()
    Extract Mathematical expression from natural language text.
    Handles patterns like:
      1)'Calculate 1+2': {'result': 3.0}
      2)'What is 3*4?': {'result': 12.0}
      3)'Compute 10-5': {'result': 5.0}
      4)'Evaluate 8/2': {'result': 4.0}
      5)'(2+3)*4 - 5/2': {'result': 17.5}

### _safe_eval()
    converts the expression into the Abstract syntax tree (AST)
    expr = "3*(4+1)"
    node = ast.parse(expr,mode="eval").body
    print(ast.dump(node))
    =========================================================== 
  | BinOp(                                                      |
  |   left = Constant(value=3),                                 |
  |   op = Mult(),                                              |
  |   right = BinOp(                                            |  
  |     left = Constant(value=4),                               |
  |     op = Add(),                                             |
  |     right = Constant(value=1)                               |  
  |   )                                                         |
  | )                                                           |    
    ===========================================================

### _eval()
    takes a single AST and recursively evaluates it and return the numeric value of the node.

### _handle_calculus_operation()
    Detects if user’s expression involves differentiation or integration.
    Uses regex-based natural language parsing:
       Examples:
        "differentiate x^2 + x^3"
        "derivation of x**2*cos(x)"
        "integrate sin(x)"
    Returns the computed symbolic result or None if no calculus operation is detected.

### _integrate()
    Symbolically integrates expressions using SymPy.
    Handles power and trigonometric expressions cleanly, returns expanded form.
    Example: "x^2 + sin(x)" → "x**3/3 - cos(x)"

### _differentiate()
    Uses SymPy to compute the symbolic derivative of a given expression.
    Converts ^ to **, simplifies and expands results to avoid factored forms.
    Example: "x^2 + x^9" → "2*x + 9*x**8"

### _safe_eval()
    Safely evaluates mathematical expressions using Abstract Syntax Trees (AST).
    Prevents arbitrary code execution by limiting allowed operations to safe math ops.
    Example:
      expr = "3*(4+1)"
      node = ast.parse(expr, mode="eval").body
      print(ast.dump(node))  # shows how Python interprets the expression structurally

 ### _eval()
    Recursively evaluates AST nodes to compute mathematical results.
    Only supports basic numeric and arithmetic operators defined in _operators.