# PyTorch Studio AI — dev workflow (docs/10-devops-deployment.md §1).
# The only commands a new contributor needs.

COMPOSE := docker compose -f infra/compose.dev.yaml

.PHONY: up down clean logs ps build test api-shell

up: ## Build (if needed) and start the full dev stack
	$(COMPOSE) up --build -d
	@echo "web  → http://localhost:3000"
	@echo "api  → http://localhost:8000/docs"
	@echo "mail → http://localhost:8025   minio → http://localhost:9001"

down: ## Stop the stack (keeps volumes)
	$(COMPOSE) down

clean: ## Stop the stack and delete volumes (fresh DB/objects)
	$(COMPOSE) down -v

logs: ## Tail all service logs
	$(COMPOSE) logs -f

ps: ## Show service status
	$(COMPOSE) ps

build: ## Rebuild images without starting
	$(COMPOSE) build

# Run the API test suite in the `test` image (runtime + dev dependencies).
# Env and the studio_test database are set up by the compose service / conftest.
test: ## Run the backend test suite in a throwaway container
	$(COMPOSE) --profile test run --rm --build test

api-shell: ## Open a shell in a throwaway api container
	$(COMPOSE) run --rm api /bin/sh
