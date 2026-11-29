"""Step and cost caps for one process."""

# Made-up prices, in dollars per token, used only to give the cost cap something to count.
PRICE_IN, PRICE_OUT = 3 / 1_000_000, 15 / 1_000_000


class BudgetExceeded(Exception):
    def __init__(self, kind: str, limit: float, used: float):
        super().__init__(f"{kind} cap reached: used {used}, limit {limit}")
        self.kind, self.limit, self.used = kind, limit, used


class Budget:
    def __init__(self, max_steps: int | None = None, max_cost_usd: float | None = None):
        self.max_steps, self.max_cost_usd = max_steps, max_cost_usd
        self.steps, self.calls, self.cost_usd = 0, 0, 0.0

    def check(self) -> None:
        """Called before every step and every provider call."""
        if self.max_steps is not None and self.steps >= self.max_steps:
            raise BudgetExceeded("steps", self.max_steps, self.steps)
        if self.max_cost_usd is not None and self.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded("cost", self.max_cost_usd, round(self.cost_usd, 4))

    def step_done(self) -> None:
        self.steps += 1

    def charge(self, prompt: str, output: str) -> None:
        """Estimate tokens as characters / 4 and add their price."""
        self.calls += 1
        self.cost_usd += len(prompt) / 4 * PRICE_IN + len(output) / 4 * PRICE_OUT
