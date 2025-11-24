.PHONY: run run-agent optimize optimize-light optimize-heavy optimize-agent optimize-models test-metrics example-optimize prompt-summary prompt-enable prompt-compare evaluate-agent compare-configs test help

.DEFAULT_GOAL := help

help:
	@echo "=========================================="
	@echo "AgentFoundry - Available Commands"
	@echo "=========================================="
	@echo ""
	@echo "Core Operations (New API):"
	@echo "  make run                 - Run demo application"
	@echo "  make run-agent AGENT=<name>"
	@echo "                           - Interactive CLI to run any agent"
	@echo "  make agent-run QUERY=\"your question\""
	@echo "                           - Run agent with query"
	@echo "  make agent-eval [AGENT=<name>]"
	@echo "                           - Evaluate agent performance (default: basic_agent)"
	@echo "  make agent-optimize MODE=light|medium|heavy"
	@echo "                           - Optimize agent prompts"
	@echo "  make test                - Run test suite"
	@echo ""
	@echo "Optimization:"
	@echo "  make optimize            - Optimize all agents (medium mode)"
	@echo "  make optimize-light      - Quick test with 5 iterations (validates setup)"
	@echo "  make optimize-heavy      - Optimize all agents (heavy/thorough mode)"
	@echo "  make optimize-agent AGENT=<name> MODE=<light|medium|heavy>"
	@echo "                           - Optimize a specific agent"
	@echo "  make optimize-models MODELS=\"model1 model2\""
	@echo "                           - Optimize with specific models"
	@echo "  make example-optimize    - Run example optimization"
	@echo ""
	@echo "Configuration Management:"
	@echo "  make prompt-summary      - View all agent configurations"
	@echo "  make prompt-enable AGENT=<name> INDEX=<index>"
	@echo "                           - Enable a specific configuration by index"
	@echo "  make prompt-compare AGENT=<name> INDEX1=<i1> INDEX2=<i2>"
	@echo "                           - Compare two configurations by index"
	@echo ""
	@echo "Evaluation:"
	@echo "  make evaluate-agent AGENT=<name>"
	@echo "                           - Evaluate current enabled config"
	@echo "  make compare-configs AGENT=<name> INDEX1=<i1> INDEX2=<i2>"
	@echo "                           - Compare configs with actual queries"
	@echo "  make test-metrics        - Test evaluation metrics"
	@echo ""
	@echo "Documentation:"
	@echo "  See docs/OPTIMIZATION_GUIDE.md for complete walkthrough"
	@echo "  See agent_foundry/README.md for technical details"
	@echo ""

run:
	@set -a && source .env && set +a && uv run main.py

# Interactive agent runner
run-agent:
ifndef AGENT
	@echo "Error: AGENT parameter is required"
	@echo "Usage: make run-agent AGENT=<agent_name>"
	@echo "Example: make run-agent AGENT=basic_agent"
	@exit 1
endif
	@echo "Starting interactive agent: $(AGENT)"
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python3 run_agent_cli.py $(AGENT)

# New API commands
agent-run:
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python cli.py run "$(QUERY)"

agent-eval:
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python cli.py eval $(if $(AGENT),$(AGENT),basic_agent)

agent-optimize:
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python cli.py optimize --mode $(if $(MODE),$(MODE),medium)

test:
	@echo "Running test suite..."
	@uv run pytest tests/ -v

optimize:
	@echo "Starting DSPY GEPA optimization for all agents..."
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python cli.py optimize --mode medium

optimize-agent:
	@echo "Optimizing specific agent: $(AGENT) with mode: $(if $(MODE),$(MODE),medium)"
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python cli.py optimize $(AGENT) --mode $(if $(MODE),$(MODE),medium)

optimize-light:
	@echo "Starting DSPY GEPA optimization (quick test - 5 iterations)..."
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python cli.py optimize --iterations 5

optimize-heavy:
	@echo "Starting DSPY GEPA optimization (heavy mode - thorough)..."
	@set -a && [ -f .env ] && source .env && set +a; \
	AGENT_MODULES=examples.agents \
	AGENT_DATASETS_DIR=$(shell pwd)/examples/datasets \
	AGENT_PROMPTS_DIR=$(shell pwd)/examples/prompts \
	uv run python cli.py optimize --mode heavy

optimize-models:
	@echo "Note: optimize-models is deprecated. Please use cli.py directly or modify agents' model lists."
	@echo "Example: python cli.py optimize basic_agent --mode medium"
	@exit 1

example-optimize:
	@echo "Running example optimization..."
	@set -a && source .env && set +a && uv run python -m agent_foundry.example_optimize

test-metrics:
	@echo "Testing evaluation metrics..."
	@uv run python -m agent_foundry.test_metrics

prompt-summary:
	@uv run python -m agent_foundry.prompt_manager summary

prompt-enable:
	@echo "Enabling configuration #$(INDEX) for agent $(AGENT)..."
	@uv run python -m agent_foundry.prompt_manager enable $(AGENT) $(INDEX)

prompt-compare:
	@echo "Comparing configurations for agent $(AGENT)..."
	@uv run python -m agent_foundry.prompt_manager compare $(AGENT) $(INDEX1) $(INDEX2)

evaluate-agent:
	@echo "Evaluating agent $(AGENT)..."
	@set -a && source .env && set +a && uv run python -m agent_foundry.evaluate_agent $(AGENT)

compare-configs:
	@echo "Comparing configurations for agent $(AGENT)..."
	@set -a && source .env && set +a && uv run python -m agent_foundry.evaluate_agent $(AGENT) --compare $(INDEX1) $(INDEX2)

