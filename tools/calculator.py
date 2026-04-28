"""
Calculator Tool — Safe math evaluation for financial computations.
"""
from crewai.tools import BaseTool


class CalculatorTool(BaseTool):
    """Evaluate mathematical expressions safely."""
    name: str = "calculator"
    description: str = (
        "Perform mathematical calculations. Input should be a valid math "
        "expression like '1500000 * 0.08 * 5' or '(revenue - costs) / revenue'. "
        "Supports: +, -, *, /, **, (), abs(), round(), min(), max()."
    )

    # Whitelist of safe functions/names
    _SAFE_NAMES: dict = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "pow": pow,
        "sum": sum,
    }

    def _run(self, expression: str) -> str:
        """Evaluate a math expression safely."""
        try:
            # Clean the expression
            expr = expression.strip()

            # Remove any non-math characters for safety
            allowed = set("0123456789.+-*/()%, absroundminmaxpowsume")
            if not all(c in allowed or c.isspace() for c in expr):
                return f"[ERROR] Expression contains invalid characters: {expr}"

            # Evaluate with restricted namespace
            result = eval(expr, {"__builtins__": {}}, self._SAFE_NAMES)

            # Format nicely
            if isinstance(result, float):
                if result > 1_000_000:
                    return f"{result:,.2f}"
                return f"{result:.4f}"
            return str(result)

        except ZeroDivisionError:
            return "[ERROR] Division by zero."
        except Exception as e:
            return f"[ERROR] Could not evaluate '{expression}': {e}"


def get_calculator_tool() -> CalculatorTool:
    """Factory function for calculator tool."""
    return CalculatorTool()
